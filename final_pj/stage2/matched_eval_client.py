"""Closed-loop matched evaluation with the same observation crop on both policy paths."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from common import atomic_json
from collect_teacher import jsonable
from rollout import rpc


def crop_image(rgb):
    import tensorflow as tf
    resized = Image.fromarray(rgb).resize((224, 224), Image.Resampling.LANCZOS)
    pixels = tf.image.convert_image_dtype(np.asarray(resized), tf.float32)
    side = tf.sqrt(tf.constant(.9, tf.float32))
    lo = (1 - side) / 2
    box = tf.reshape(tf.stack([lo, lo, lo + side, lo + side]), (1, 4))
    cropped = tf.image.crop_and_resize(pixels[None], box, [0], (224, 224))[0]
    return tf.image.convert_image_dtype(tf.clip_by_value(cropped, 0., 1.), tf.uint8, saturate=True).numpy()


def run_episode(job, row, policy, output):
    import imageio.v2 as imageio
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    folder = output / row['task']
    folder.mkdir(exist_ok=True)
    video = folder / (row['state_id'] + '.mp4')
    temp = video.with_suffix('.partial.mp4')
    env = simpler_env.make(row['task'])
    steps, timings, error, info = 0, [], '', {}
    trace = [] if job.get('record_outcomes') else None
    start = time.monotonic()
    try:
        native = env.unwrapped
        native._xy_configs = [np.asarray(row['init_xys'])]
        native._quat_configs = [np.asarray(row['init_rot_quats'])]
        obs, reset = env.reset(seed=row['env_seed'], options={'obj_init_options': {'episode_id': 0}})
        assert env.spec.max_episode_steps == row['max_steps']
        assert not native.agent.controller.controllers['arm']._normalize_action
        instruction = env.get_language_instruction()
        rpc(policy, {'reset': True})
        with imageio.get_writer(temp, fps=5, macro_block_size=1) as writer:
            first_pixels = None
            for _ in range(row['max_steps']):
                image = np.ascontiguousarray(get_image_from_maniskill2_obs_dict(env, obs))
                writer.append_data(image)
                pixels = crop_image(image)
                request = {'observation.images.top': pixels, 'observation.state': obs, 'task': instruction}
                if steps == 0:
                    first_pixels = hashlib.sha256(pixels.tobytes()).hexdigest()
                    if job['suite'] != 'course':
                        request['_episode_seed'] = row['model_seed']
                tick = time.monotonic()
                try:
                    chunk = np.asarray(rpc(policy, request))
                except TimeoutError as exc:
                    error = str(exc)
                    break
                timings.append(time.monotonic() - tick)
                expected = 4 if job['model'].startswith('P') else 1
                if chunk.shape != (expected, 7):
                    raise ValueError(f'Policy interface returned {chunk.shape}, expected {(expected,7)}')
                action = chunk[0].astype(np.float32, copy=True)
                if not np.isfinite(action).all() or action[-1] not in (-1., 1.):
                    error = 'Invalid environment action'
                    break
                obs, _, _, truncated, info = env.step(action)
                steps += 1
                if trace is not None:
                    dist = np.linalg.norm(native.episode_source_obj.pose.p[:2] -
                                          native.episode_target_obj.pose.p[:2])
                    trace.append(dict(step=steps, action=action.tolist(), xy_distance_m=float(dist),
                                      grasp=bool(info['is_src_obj_grasped']),
                                      stable=bool(info['consecutive_grasp']),
                                      success=bool(info['success'])))
                if truncated:
                    break
            writer.append_data(np.ascontiguousarray(get_image_from_maniskill2_obs_dict(env, obs)))
    finally:
        env.close()
    temp.replace(video)
    record = dict(row, model=job['model'], suite=job['suite'], protocol_id=job['protocol_id'],
                  checkpoint_sha256=job['checkpoint_sha256'], manifest_sha256=job['manifest_sha256'],
                  instruction=instruction, reset_info=jsonable(reset), initial_crop_sha256=first_pixels,
                  final_info=jsonable(info), stable_grasp=bool(info.get('episode_stats', {}).get('consecutive_grasp')),
                  success=int(bool(info.get('success')) and not error), exception=error, control_steps=steps,
                  policy_calls=len(timings), infer_seconds=timings, elapsed_seconds=time.monotonic()-start,
                  video=str(video.relative_to(output)))
    if trace is not None:
        record['outcomes'] = trace
    atomic_json(video.with_suffix('.json'), record)
    print(row['state_id'], 'steps', steps, 'success', record['success'], error, flush=True)
    return error


def main(path, port):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    from policy_server_client.websocket_policy_client import WebsocketPolicyClient
    job = json.loads(path.read_text())
    out = path.parent
    policy = WebsocketPolicyClient('localhost', port)
    try:
        assert rpc(policy, {'new_model_path': job['checkpoint']}, timeout=600)['status'] == 'model switched'
        for row in job['states']:
            marker = out / row['task'] / (row['state_id'] + '.json')
            if marker.exists() and job['suite'] != 'course':
                saved = json.loads(marker.read_text())
                assert saved['protocol_id'] == job['protocol_id'] and (out / saved['video']).is_file()
                continue
            # The course seeded the server once for all 20 episodes. Replay the whole
            # small block after an interruption to reproduce its policy RNG progression.
            error = run_episode(job, row, policy, out)
            if error:
                if job['suite'] == 'smoke':
                    raise RuntimeError(error)
                policy._ws.close()
                policy = WebsocketPolicyClient('localhost', port)
    finally:
        policy._ws.close()


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]))
