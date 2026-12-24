"""Final checks for a queued curve, including a site-supplied stopping envelope."""
import math
import numpy as np

from .trajectory_planner import check_stop_and_jerk, sample_curve, position_extrema


def fit_knots(start, targets, tolerance, low, high):
    """Box QP: minimize tracking error + second differences, fixing both ends."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid fitting tolerance")
    if not tolerance or len(targets) < 2:
        return targets
    y = np.vstack((start, targets))
    if not np.isfinite(y).all() or (y < low).any() or (y > high).any():
        raise ValueError("raw targets outside joint limits")
    lower = np.maximum(y - tolerance, low)
    upper = np.minimum(y + tolerance, high)
    lower[[0, -1]] = upper[[0, -1]] = y[[0, -1]]
    # ||D2|| <= 4. A fixed step 1/(1+4^2) is valid for this SPD Hessian.
    x = y.copy()
    for _ in range(400):
        diff = np.diff(x, n=2, axis=0)
        grad = x - y
        grad[:-2] += diff
        grad[1:-1] -= 2*diff
        grad[2:] += diff
        nxt = np.clip(x - grad/17, lower, upper)
        if abs(nxt-x).max() < 1e-11:
            return nxt[1:]
        x = nxt
    raise ValueError("trajectory fitting QP did not converge")


def _rows(scene, key, columns):
    rows = np.asarray(scene[key], dtype=float)
    if rows.ndim != 2 or not len(rows) or rows.shape[1] != columns or not np.isfinite(rows).all():
        raise ValueError(f"invalid scene field {key}")
    return rows


def check_scene(plan, scene, low, high):
    """Modified DH [a, alpha, d, offset], local link spheres and base obstacles."""
    dh = _rows(scene, "mdh", 4)
    links = _rows(scene, "link_spheres", 5)
    world = _rows(scene, "obstacle_spheres", 4)
    margin = float(scene["stop_margin_m"])
    stop = np.asarray(scene["stop_margin_rad"], dtype=float)
    if (len(dh) != 7 or set(links[:, 0]) != set(range(1, 8))
            or min(links[:, -1].min(), world[:, -1].min()) <= 0
            or not math.isfinite(margin) or margin <= 0 or stop.shape != (7,)
            or not np.isfinite(stop).all() or (stop <= 0).any()):
        raise ValueError("invalid collision or stop envelope")
    lo, hi = position_extrema(plan)
    if (lo-stop < low).any() or (hi+stop > high).any():
        raise ValueError("stopping envelope exceeds joint limits")
    _, q, _, _ = sample_curve(plan)
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    bodies = []
    for i, (a, alpha, d, offset) in enumerate(dh):
        c, s = np.cos(q[:, i]+offset), np.sin(q[:, i]+offset)
        ca, sa = math.cos(alpha), math.sin(alpha)
        local = np.zeros_like(transform)
        for k, column in enumerate(((c, s*ca, s*sa, 0), (-s, c*ca, c*sa, 0),
                                    (0, -sa, ca, 0), (a, -sa*d, ca*d, 1))):
            for j, value in enumerate(column):
                local[:, j, k] = value
        transform = transform @ local
        for _, x, y, z, radius in links[links[:, 0] == i+1]:
            center = (transform @ np.array([x, y, z, 1.]))[:, :3]
            if not np.isfinite(center).all():
                raise ValueError("invalid forward kinematics")
            for obstacle in world:
                if np.any(np.linalg.norm(center-obstacle[:3], axis=1) <= radius+obstacle[3]+margin):
                    raise ValueError(f"environment collision or stop envelope at link {i+1}")
            for other, point, size in bodies:
                if i-other > 1 and np.any(np.linalg.norm(center-point, axis=1) <= radius+size+2*margin):
                    raise ValueError(f"self collision or stop envelope at links {other+1}, {i+1}")
            bodies.append((i, center, radius))


def check_window(plan, cfg, hardware, *, inherited=None):
    jerk = cfg.get("hardware_jerk_rad_s3" if hardware else "sim_jerk_rad_s3")
    if jerk is None:
        raise ValueError("queued motion requires a configured jerk limit")
    check_stop_and_jerk(plan, float(jerk), inherited=inherited)
    scene = cfg.get("collision_scene")
    if hardware and not scene:
        raise ValueError("hardware queue requires calibrated collision and stop envelopes")
    if scene:
        prefix = "hardware" if hardware else "sim"
        check_scene(plan, scene, cfg[prefix+"_min"], cfg[prefix+"_max"])
