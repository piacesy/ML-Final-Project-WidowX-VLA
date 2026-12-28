"""Post-hoc physical audit of the fixed WidowX cube rollouts.

Replay archived actions without a policy. The logged score is never replaced.
Do not call evaluate() a second time: that changes the grasp counter.
"""
import argparse
from pathlib import Path

import numpy as np

from collect_teacher import jsonable
from failure_study import RUN, TASKS, atomic_json, digest, read

OUT = RUN / 'diagnostics' / 'cube_replay'
TASK = TASKS[3]


def snapshot(env, info):
    """Reconstruct the conditions of PutOnInSceneEnv.evaluate from poses and contacts."""
    source = env.episode_source_obj
    target = env.episode_target_obj
    delta = env.source_obj_pose.p - env.target_obj_pose.p
    s_half = env.episode_source_obj_bbox_world / 2
    t_half = env.episode_target_obj_bbox_world / 2
    xy_limit = np.linalg.norm(t_half[:2]) + .003
    xy = np.linalg.norm(delta[:2])
    z_ok = delta[2] > 0 and delta[2] - t_half[2] - s_half[2] <= .02
    robot = {link.name for link in env.agent.robot.get_links()}
    contacts = []
    for contact in env._scene.get_contacts():
        names = [contact.actor0.name, contact.actor1.name]
        if source.name not in names:
            continue
        impulse = np.linalg.norm(np.sum([p.impulse for p in contact.points], axis=0))
        if impulse > 1e-6:
            contacts.append(names[1 - names.index(source.name)])
    external = set(contacts) - robot - {target.name}
    assert bool(info['success']) == bool(xy <= xy_limit and z_ok and not external)
    return dict(
        com_delta_m=delta.tolist(), xy_m=float(xy), xy_limit_m=float(xy_limit),
        xy_ok=bool(xy <= xy_limit), z_ok=bool(z_ok), other_contact=sorted(external),
        target_contact=target.name in contacts, robot_contact=bool(robot.intersection(contacts)),
        source_m=env.source_obj_pose.p.tolist(), target_m=env.target_obj_pose.p.tolist(),
    )


def replay(record):
    import simpler_env
    env = simpler_env.make(record['task'])
    try:
        native = env.unwrapped
        native._xy_configs = [np.asarray(record['init_xys'])]
        native._quat_configs = [np.asarray(record['init_rot_quats'])]
        _, reset = env.reset(seed=record['env_seed'], options={'obj_init_options': {'episode_id': 0}})
        assert jsonable(reset) == record['reset_info'], 'Reset mismatch'
        steps = []
        worst = 0.
        for i, row in enumerate(record['outcomes'], 1):
            action = np.asarray(row['action'], np.float32)
            _, _, _, truncated, info = env.step(action)
            assert bool(truncated) == (i == record['max_steps'])
            assert i == row['step'] and bool(info['success']) == row['success']
            assert bool(info['consecutive_grasp']) == row['stable']
            assert bool(info['is_src_obj_grasped']) == row['grasp']
            distance = np.linalg.norm(native.episode_source_obj.pose.p[:2] -
                                      native.episode_target_obj.pose.p[:2])
            worst = max(worst, abs(float(distance) - row['xy_distance_m']))
            assert worst < 1.e-5, (record['state_id'], i, worst)
            steps.append(snapshot(native, info))
        assert len(steps) == record['max_steps'] and bool(info['success']) == bool(record['success'])
        return dict(steps=steps, max_xy_error_m=worst, reset_and_flags_agree=True)
    finally:
        env.close()


def main(groups, include_never=False):
    for group in groups:
        files = sorted(RUN.joinpath('formal',group,TASK).glob('3_formal_*.json'))
        assert len(files) == 30, (group, len(files))
        for src in files:
            record = read(src)
            assert record['task'] == TASK and record['partition'] == 'formal'
            if record['exception']:
                continue
            if not include_never and not any(r['success'] for r in record['outcomes']):
                continue
            dest = OUT/group/src.name
            if dest.exists():
                old = read(dest)
                assert old['log_sha256'] == digest(src) and old['reset_and_flags_agree']
                assert old['code_sha256'] == digest(Path(__file__))
                continue
            result = replay(record)
            result.update(group=group, state_id=record['state_id'], code_sha256=digest(Path(__file__)),
                          log_sha256=digest(src))
            atomic_json(dest, result)
            print(group, src.stem, result['max_xy_error_m'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('groups', nargs='+')
    p.add_argument('--include-never', action='store_true', help='Also replay episodes with no success flag')
    args = p.parse_args()
    main(args.groups, args.include_never)
