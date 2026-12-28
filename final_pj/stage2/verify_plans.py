"""Rebuild the 13 failure-study schedules offline. Only NumPy and SciPy are needed."""
import csv
import hashlib
import io
from collections import Counter

import numpy as np

from common import ROOT
from failure_plans import make_plan, match, units, verify
from failure_study import read


def main():
    evidence = ROOT / 'report/evidence/supplement'
    train = read(evidence/'train.json')
    cuts = read(evidence/'cuts.json')
    triples = read(evidence/'triples.json')
    assert len(cuts) == 66
    for row in train:
        if row['state_id'] in cuts:
            item = cuts[row['state_id']]
            assert item['passed'] and item['sha256'] == row['npz_sha256']
    for left, right in zip(match(train), triples, strict=True):
        assert abs(left['max_xy_mm'] - right['max_xy_mm']) < 1e-9
        assert dict(left, max_xy_mm=right['max_xy_mm']) == right
    with (evidence/'training_exposure.csv').open(newline='') as stream:
        records = list(csv.DictReader(stream))
    assert Counter(r['seed'] for r in records) == {'42':7,'43':3,'44':3}
    assert len({(r['seed'],r['group']) for r in records}) == 13
    for seed in (42,43,44):
        base = units(train, triples, seed)
        for row in records:
            if int(row['seed']) != seed:
                continue
            group = row['group']
            plan = make_plan(base, train, triples, group, seed, cuts)
            audit = verify(plan, base, train, group)
            for k in ('valid_sim_actions','unique_sim_starts'):
                assert audit[k] == int(row[k])
            for stage, column in [('success','sim_success'),('never','never'),('stable_fail','stable_fail')]:
                assert audit['stages'].get(stage,0) == int(row[column])
            buf = io.BytesIO()
            np.save(buf, plan, allow_pickle=False)
            assert hashlib.sha256(buf.getvalue()).hexdigest() == row['train_plan_sha256']
            print(seed, group, 'verified', len(plan), 'starts')


if __name__ == '__main__':
    main()
