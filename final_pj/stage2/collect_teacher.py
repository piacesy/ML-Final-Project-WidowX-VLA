"""Bridge action conversion and JSON helpers for the rollout client."""
import numpy as np


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "p") and hasattr(value, "q"):
        return {"p": value.p.tolist(), "q": value.q.tolist()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def axis_angle_to_matrix(v: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(v))
    if theta < 1e-10:
        return np.eye(3)
    axis = v / theta
    x, y, z = axis
    c, s, one = np.cos(theta), np.sin(theta), 1.0 - np.cos(theta)
    return np.array(
        [[c + x*x*one, x*y*one-z*s, x*z*one+y*s],
         [y*x*one+z*s, c+y*y*one, y*z*one-x*s],
         [z*x*one-y*s, z*y*one+x*s, c+z*z*one]], dtype=np.float64)


def action_env_to_bridge(action: np.ndarray) -> np.ndarray:
    """Invert BridgeSimplerAdapter's RPY -> axis-angle conversion."""
    from src.utils.geometry import mat2euler

    action = np.asarray(action, dtype=np.float64)
    rpy = np.asarray(mat2euler(axis_angle_to_matrix(action[3:6]), "sxyz"))
    # Bridge and Simpler use the same world-frame translational delta here; the
    # adapter only converts the rotational representation and gripper convention.
    return np.concatenate([action[:3], rpy, [(action[6] + 1.0) / 2.0]]).astype(np.float32)
