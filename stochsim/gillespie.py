"""Gillespie direct method, written from scratch (no simulation library)."""
import math

import numpy as np


def make_rng(seed=None):
    return np.random.default_rng(seed)


def gillespie(model, t_end, rng):
    """Simulate one trajectory with the direct method.

    Returns (times, states): times has shape (n,), states has shape (n, S).
    The first row is the initial state at t = 0; one further row is recorded
    at every reaction firing.
    """
    t = 0.0
    x = model.x0.copy()
    times = [0.0]
    states = [x.copy()]

    while True:
        a = model.propensities(x)
        a0 = a.sum()
        if a0 <= 0.0:
            break                                  # nothing can happen
        r1 = 1.0 - rng.random()                    # in (0, 1], avoids log(0)
        tau = -math.log(r1) / a0                   # r1 decides WHEN
        if t + tau > t_end:
            break
        r2 = rng.random()                          # r2 decides WHICH
        target = r2 * a0
        cum = np.cumsum(a)
        j = int(np.searchsorted(cum, target, side="left"))
        if j >= len(a):                            # floating-point guard
            j = len(a) - 1
        while a[j] == 0.0 and j > 0:               # never fire an impossible reaction
            j -= 1
        t += tau
        x = x + model.stoich[j]
        times.append(t)
        states.append(x.copy())

    return np.array(times), np.array(states)
