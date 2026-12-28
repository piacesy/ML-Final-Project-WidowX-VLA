"""Replay only the selected late-failure train episodes to define E4's cut."""
import numpy as np
from failure_study import DATA, RAW, RUN, TASKS, atomic_json, freeze, read, digest


def main():
    import simpler_env
    rows={r['state_id']:r for r in read(DATA/'train.json')}
    cuts={}
    for item in read(DATA/'triples.json'):
        if item['task'] not in TASKS[2:]:
            continue
        sid=item['stable_fail']
        r=rows[sid]
        path=RAW/r['arrays']
        marker=RUN/'replay'/(sid+'.json')
        assert r['partition']=='train' and r['teacher_stage']=='stable_fail' and digest(path)==r['npz_sha256']
        if marker.is_file():
            audit=read(marker)
            assert audit['passed'] and audit['sha256']==r['npz_sha256']
        else:
            env=simpler_env.make(r['task'])
            try:
                env.unwrapped._xy_configs=[np.array(r['init_xys'])]
                env.unwrapped._quat_configs=[np.array(r['init_rot_quats'])]
                obs,_=env.reset(seed=r['env_seed'],options={'obj_init_options':{'episode_id':0}})
                stable,ever,trace=[],[],[]
                with np.load(path,allow_pickle=False) as z:
                    positions=[obs['agent']['eef_pos'].copy()]
                    for cmd in z['action_env']:
                        obs,_,_,_,info=env.step(cmd.copy())
                        positions.append(obs['agent']['eef_pos'].copy())
                        stable.append(bool(info['consecutive_grasp']))
                        ever.append(bool(info['is_src_obj_grasped']))
                        trace.append(bool(info['success']))
                    err=float(np.max(np.abs(np.asarray(positions)-z['state_raw'])))
                    passed=err<1e-4 and np.array_equal(trace,z['success_trace']) and any(stable) and not trace[-1]
                    audit=dict(sha256=r['npz_sha256'],passed=bool(passed),max_state_error=err,
                               first_stable=stable.index(True)+1 if any(stable) else None,
                               grasp=ever,stable=stable,success=trace)
                atomic_json(marker,audit)
                if not passed:
                    raise RuntimeError(f'Failed replay {marker}')
            finally:
                env.close()
        cuts[sid]={k:audit[k] for k in ('sha256','first_stable','passed')}
        print(len(cuts),sid,audit['first_stable'],audit['max_state_error'],flush=True)
    assert len(cuts)==66
    freeze(DATA/'cuts.json',cuts)


if __name__=='__main__':
    main()
