"""Create and CPU-check only the prespecified E1R/E2/E3 replications.

Invoked in the training uv environment with CUDA disabled. Files used by the
running seed-42 queue are immutable; seed-specific tables live beside seed_42.
"""
import os

import numpy as np

from failure_study import DATA, RUN, digest, freeze, read
import failure_plans as plans

GROUPS = ('E1R', 'E2', 'E3')
SEEDS = (43, 44)


def verify_pairing(seed):
    folder = DATA/f'seed_{seed}'
    rows = read(DATA/'train.json')
    triples = read(DATA/'triples.json')
    a, b, c = (np.load(folder/(g+'.npy')) for g in GROUPS)
    replacement = a[:,0] != b[:,0]
    assert replacement.sum() == 3180 and np.array_equal(replacement, a[:,0] != c[:,0])
    assert np.array_equal(a[:,1:], b[:,1:]) and np.array_equal(a[:,1:], c[:,1:])
    assert not set(a[replacement,0]) & set(a[~replacement,0])
    assert len(set(a[replacement,2])) == 66
    for arr, stage in zip((a,b,c), ('success','never','stable_fail')):
        for i, t, j, _ in arr[replacement]:
            assert j >= 0 and rows[i]['state_id'] == triples[j][stage]
            assert rows[i]['partition'] == 'train' and rows[i]['teacher_stage'] == stage
            assert 0 <= t <= 56
    # For every seed only sampling, augmentation and training RNG can change.
    sizes = []
    for group in GROUPS:
        original = DATA/'seed_42'
        base = read(original/f'{group}.json')
        spec = read(folder/f'{group}.json')
        for k in ('train','triples','bridge','states','sources','unique_sim_starts','unique_sim_episodes'):
            assert base[k] == spec[k], (group,k,base[k],spec[k])
        assert spec['sha256'] == digest(folder/f'{group}.npy') != base['sha256']
        assert (folder/f'{group}.yaml').read_text() == (original/f'{group}.yaml').read_text().replace(
            'seed: 42\n',f'seed: {seed}\n')
        sizes.append(spec['valid_sim_actions'])
    assert len(set(sizes)) == 1
    return dict(seed=seed, identical_slots=int((~replacement).sum()), matched_slots=int(replacement.sum()),
                matched_trajectories_per_source=66, valid_sim_actions=sizes[0],
                unique_sim_starts=base['unique_sim_starts'], unique_sim_episodes=base['unique_sim_episodes'])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU preparation requires CUDA_VISIBLE_DEVICES=""'
    import failure_check as check
    # Restrict the original builder to the three requested treatments, in this process only.
    plans.MIX = {key:plans.MIX[key] for key in GROUPS}
    for seed in SEEDS:
        output = RUN/'replicates'/f'seed_{seed}'
        output.mkdir(exist_ok=True,parents=True)
        check.RUN = output
        plans.prepare(seed)
        check.main(seed,GROUPS)
        result = verify_pairing(seed)
        freeze(output/'pairing.json', result)
        print('Verified', result, flush=True)


if __name__ == '__main__':
    main()
