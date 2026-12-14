"""The edited hydrodynamics module must return exactly what the file before the edit returned when wall_strength is absent or 0."""
import importlib.util
import sys

import numpy as np

from microbubble import hydrodynamics as new

spec = importlib.util.spec_from_file_location("old_hydro", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

rng = np.random.default_rng(3)
flow, body = [], []
for n in (1, 2, 5, 40, 160):
    for trial in range(4):
        radius = rng.uniform(3e-6, 6e-6, n)
        x = rng.normal(0.0, 4e-6 * n ** (1 / 3) * 2.2, (n, 3))
        force = rng.normal(0.0, 2e-10, (n, 3))
        drag = radius * rng.uniform(0.8, 1.6, n)
        normals = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        offsets = np.array([x[:, 2].max() + radius.mean() * 1.2, x[:, 1].max() + 3 * radius.mean()])
        for walls in (None, (normals, offsets)):
            a = old.body_drag_force(x, force, radius, drag, walls)
            body.append(np.array_equal(a, new.body_drag_force(x, force, radius, drag, walls)))
            for gap in (None, 2e-7, 3e-6):
                for turning in (False, True):
                    if turning and gap is None:
                        continue
                    a = old.interaction_force(x, force, radius, drag, walls, gap, turning)
                    b = new.interaction_force(x, force, radius, drag, walls, gap, turning)
                    c = new.interaction_force(x, force, radius, drag, walls, gap, turning, 0.0, 150e-6)
                    flow.append(np.array_equal(a, b) and np.array_equal(a, c))
print("interaction_force cases", len(flow), "bit-identical", sum(flow), "; body_drag_force cases", len(body), "bit-identical", sum(body))
print("tube factor at 20, 40, 60, 80, 100 um in a 150 um channel:", np.round(new.tube_factor(np.array([20, 40, 60, 80, 100]) / 150), 2))
