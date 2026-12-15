"""
S3c - Disturbances the S3b classifiers were not trained on
==========================================================

Purpose
-------
S3b trained and tested its classifiers on the same four kinds of hop. S3c asks
what those classifiers do with a disturbance they have never seen. This file
is the first step: the generators for three new disturbances and a check that
each has the mean residual energy it is supposed to have. The classifiers are
not run here yet.

Model (same residual model as S3b: n pilots s_i = +-1, w_i ~ N(0, sigma^2))
---------------------------------------------------------------------------
    tone        : x_i = A cos(2 pi f i + phi) + w_i,  A = sqrt(2 D) * sigma,
                  f uniform in (0, 0.5), phi uniform in (0, 2 pi), one per hop
    pulsed      : x_i = sqrt(1 + D / Q) * w_i on a block of Q * n pilots that
                  starts at a random position, x_i = w_i on the others
    ramp fade   : x_i = -g_i * s_i + w_i, where g_i rises linearly from 0 to
                  its largest value across the hop, scaled so that the mean
                  of g_i^2 is D * sigma^2

As in S3b, D is the disturbance-to-noise ratio and every disturbance has mean
residual energy (1 + D) sigma^2 per sample, so the energy alone does not give
the new classes away.

Verification
------------
1. Mean T = n (1 + D) for the three new disturbances, and mean
   C = -sum(g_i) / (sigma sqrt(n)) for the ramp fade. |z| < 4 at every point.

Outputs
-------
None yet. The script prints the check table and PASS or FAIL.
"""

import numpy as np

from s1_fh_partial_band_jamming import db_to_linear
from s3b_cause_classification import N, SIGMA, features, z_mean

# Parameters (assumed values)
SEED = 2027
NEW_CLASSES = ["tone", "pulsed", "ramp fade"]
PULSE_FRACTION = 0.25                 # Q: part of the hop hit by the pulsed jammer
N_CHECK = 50_000                      # hops per class in verification 1
DNR_CHECK_DB = [0.0, 6.0]
Z_LIMIT = 4.0

RAMP = np.arange(N) / (N - 1)                       # 0 .. 1 across the hop
RAMP_SCALE = 1.0 / np.sqrt(np.mean(RAMP ** 2))      # makes mean(g_i^2) = D sigma^2


def ramp_gain(dnr):
    """Gain drop g_i of the ramp fade at D = dnr (linear)."""
    return np.sqrt(dnr) * SIGMA * RAMP_SCALE * RAMP


def generate_unseen(label, num, dnr, rng):
    """Pilots s and residuals x for num hops of one new disturbance at D = dnr (linear)."""
    s = 2.0 * rng.integers(0, 2, size=(num, N)) - 1.0
    w = SIGMA * rng.normal(size=(num, N))
    if label == 0:                                   # tone
        f = rng.uniform(0.0, 0.5, size=(num, 1))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(num, 1))
        x = np.sqrt(2.0 * dnr) * SIGMA * np.cos(2.0 * np.pi * f * np.arange(N) + phi) + w
    elif label == 1:                                 # pulsed: noise on part of the hop
        width = int(round(PULSE_FRACTION * N))
        start = rng.integers(0, N - width + 1, size=(num, 1))
        hit = (np.arange(N) >= start) & (np.arange(N) < start + width)
        x = np.where(hit, np.sqrt(1.0 + dnr * N / width), 1.0) * w
    else:                                            # ramp fade: gain falls during the hop
        x = -ramp_gain(dnr) * s + w
    return s, x


def main():
    rng = np.random.default_rng(SEED)
    print(f"n = {N} pilots, {N_CHECK} hops per class and D")
    print(f"{'class':<10} {'D [dB]':>7} {'stat':>5} {'mean':>10} {'expected':>10} {'z':>7}")
    worst = 0.0
    for dnr_db in DNR_CHECK_DB:
        dnr = db_to_linear(dnr_db)
        for label, name in enumerate(NEW_CLASSES):
            s, x = generate_unseen(label, N_CHECK, dnr, rng)
            t, c, _ = features(s, x)
            rows = [("T", t, N * (1.0 + dnr))]
            if name == "ramp fade":
                rows.append(("C", c, -np.sum(ramp_gain(dnr)) / (SIGMA * np.sqrt(N))))
            for stat, values, expected in rows:
                z = z_mean(values, expected)
                worst = max(worst, abs(z))
                print(f"{name:<10} {dnr_db:>7.1f} {stat:>5} {values.mean():>10.4f} {expected:>10.4f} {z:>7.2f}")
    ok = worst < Z_LIMIT
    print(f"VERIFICATION 1 (generator vs closed form, max |z| = {worst:.2f} < {Z_LIMIT}): "
          f"{'PASS' if ok else 'FAIL'}")
    print(f"OVERALL: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
