"""The Bronze bot: the code of the driver you're racing. You don't need to edit this file.

An LLM wrote it. It doesn't learn anything. It follows a formula: steer along the
bend, and brake if the next corner is too tight for the current speed. It decides
60 times per second, and it can steer and brake by any amount. Your car decides 15
times per second and picks from 9 actions.

The race uses a recording of its laps, so changing this file won't slow Bronze down.
"""
import math
import numpy as np

# Strategy (revised for solid barriers):
# 1. Steering = feedforward + feedback, in the steer-angle domain:
#    delta = atan(L*kappa_ff) - K_H*heading_error - atan(K_E*lateral_offset/(v+V0)).
#    Feedforward follows the track curvature ~80 px ahead. Feedback (Stanley-style) keeps the car centred.
# 2. Slide limit: lateral accel v^2*kappa <= 2600, so |kappa_cmd| <= 0.95*2600/v^2.
#    Commands above that just slide the car into the wall, so they are clipped.
# 3. Speed envelope: v_i = sqrt(0.88*2600/|kappa_i|) per waypoint (kappa = max of neighbours, capped at 420).
#    Brake need = max_i (v^2 - v_i^2)/(2 d_i). Brake at up to 88% of 520 px/s^2. Otherwise accelerate toward the envelope.
# 4. Wall safety: slower cap when far off the centre line. No throttle while hit_wall is True.
# Rays are unused. Untested against the simulator. Tune K_E, LAT_MARGIN and BRAKE_MARGIN first.

WHEELBASE = 14.0
MAX_STEER = math.radians(42.0)
V_TOP = 420.0
ACC = 260.0
BRAKE = 520.0
SLIDE = 2600.0        # lateral accel limit: v^2 * kappa <= SLIDE
KF = 0.95             # fraction of slide limit used for steering commands
LAT_MARGIN = 0.88     # fraction of slide limit used for corner speeds
BRAKE_MARGIN = 0.88   # fraction of braking limit used for braking
KP = 3.0              # 1/s, speed-error gain
K_H = 1.0             # heading feedback gain
K_E = 4.0             # lateral feedback gain
V0 = 60.0             # softens lateral feedback at low speed (px/s)
FF_INDEX = 1          # waypoint used for feedforward curvature (~80 px ahead)
WIDE_OFFSET = 9.0     # px from centre line before the wide-offset speed cap applies
WIDE_CAP = 250.0      # px/s cap when far off centre


class Driver:
    def __init__(self):
        pass

    def act(self, obs: dict) -> tuple[float, float]:
        v = float(obs["speed"])
        wp = np.asarray(obs["waypoints"], dtype=float).reshape(-1, 2)
        kap = np.asarray(obs["curvature_ahead"], dtype=float).reshape(-1)
        n = len(wp)
        d = np.maximum(np.hypot(wp[:, 0], wp[:, 1]), 1.0)
        lat = float(obs["lateral_offset"])
        psi = float(obs["heading_error"])
        hit = bool(obs["hit_wall"])

        # ---- Steering: feedforward + feedback, in steer-angle domain ----
        k_ff = float(kap[min(FF_INDEX, n - 1)])
        delta = math.atan(WHEELBASE * k_ff) - K_H * psi - math.atan(K_E * lat / (v + V0))
        delta = max(-MAX_STEER, min(MAX_STEER, delta))

        # Clip to the tyre slide limit: kappa <= 2600/v^2
        kappa_cmd = math.tan(delta) / WHEELBASE
        if v > 1.0:
            lim = KF * SLIDE / (v * v)
            kappa_cmd = max(-lim, min(lim, kappa_cmd))
        delta = math.atan(WHEELBASE * kappa_cmd)
        steer = max(-1.0, min(1.0, delta / MAX_STEER))

        # ---- Speed envelope from curvature ahead ----
        k = np.abs(kap[:n])
        kpad = np.concatenate(([k[0]], k, [k[-1]]))
        kmax = np.maximum(np.maximum(kpad[:-2], kpad[1:-1]), kpad[2:])
        vi = np.minimum(V_TOP, np.sqrt(LAT_MARGIN * SLIDE / np.maximum(kmax, 1e-6)))

        vcap = WIDE_CAP if abs(lat) > WIDE_OFFSET else V_TOP

        b = BRAKE * BRAKE_MARGIN
        # Max speed now from which every waypoint can still be reached with decel b
        allowed = min(vcap, float(np.min(np.sqrt(vi * vi + 2.0 * b * d))))
        # Decel needed right now to meet every waypoint limit
        need = float(np.max((v * v - vi * vi) / (2.0 * d)))
        decel_req = max(need, KP * (v - allowed))

        # ---- Throttle ----
        if decel_req > 0.0:
            throttle = -min(1.0, decel_req / b)
        else:
            throttle = min(1.0, KP * (allowed - v) / ACC)

        if hit:
            throttle = min(throttle, 0.0)  # never add speed while scraping a wall

        throttle = max(-1.0, min(1.0, throttle))
        return float(steer), float(throttle)
