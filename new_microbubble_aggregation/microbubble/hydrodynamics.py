"""Local pair-normal lubrication resistance; per-bubble Stokes drag outside the activation range.
body_drag_force() is the optional whole-cluster drag (run switch cluster_drag = "body", off by default).

sparse_resistance() is the resistance matrix of the pretraining tier. The frozen dense
resistance() it reproduces (same pairs, coefficients and blocks) was removed with the frozen
HF/LF path on 2026-11-06 (user decision; last in commit 03e0701).
"""

import numpy as np

BODY_LINK_OVER_SUM = 1.25           # centres closer than this times the sum of the two contact radii: same block
BODY_WALL_GAP_OVER_RADIUS = 0.1     # surface closer to a wall than this times the own radius: the block rests on that wall


def lubrication_terms(radius_i, radius_j):
    """Coefficients (k1, k2, k3) of 2 X11A = k1 / xi - k2 ln xi - k3 xi ln xi, the singular part of
    the squeeze resistance of two spheres along their line of centres (Jeffrey & Onishi 1984,
    J. Fluid Mech. 139, 261, eqs. 3.15, 3.17, 3.19; as restated by Townsend 2018, arXiv:1802.08226),
    in units of 6 pi mu radius_i, with lambda = radius_j / radius_i and xi = 2 h / (radius_i + radius_j).
    Twice the coefficients, so that equal spheres (lambda = 1) give exactly the constants of the
    equal-sphere formula used before 2026-11-07: 0.5, 0.45 and 3/56.
    """
    lam = radius_j / radius_i
    cube = (1 + lam) ** 3
    k1 = 2 * (2 * lam * lam / cube)
    k2 = 2 * (lam * (1 + 7 * lam + lam * lam) / (5 * cube))
    k3 = 2 * ((1 + 18 * lam - 29 * lam**2 + 18 * lam**3 + lam**4) / (42 * cube))
    return k1, k2, k3


def sparse_resistance(x, radius, radii_m, activation=0.1, floor=0.001, drag_radii_m=None):
    """Pair-normal lubrication resistance A (3n x 3n, sparse CSC) from KD-tree neighbours.

    In units of 6 pi mu radius (radius: the reference radius that also scales the displacements
    of the contact step). Diagonal: each bubble's Stokes drag, radii_m / radius (1 for every bubble
    when all have the reference radius). Every pair with xi = 2 h / (R_i + R_j) < activation
    (h = d - R_i - R_j, the surface gap) adds c (n n^T) blocks, c = (R_i / radius) (X11A(xi) -
    X11A(activation)) with the singular part of X11A for two unequal spheres (lubrication_terms),
    xi floored at `floor`. Since 2026-11-07 (bubbles differ in size); with equal radii the same
    matrix as before bit for bit (same pairs, xi = h / R, the equal-sphere constants). Same matrix
    as the frozen dense resistance() (removed 2026-11-06) for equal bubbles, which assembled all
    pairs; only the storage and the neighbour search differed. Used by the pretraining tier.
    drag_radii_m (2026-12-06, grouped bubbles): the radius of each particle's Stokes drag when it differs from
    its contact radius radii_m (a particle that stands for a group of bubbles: the sum of their radii); the
    diagonal is then drag_radii_m / radius, the pair blocks still go by radii_m. None: as before.
    """
    from scipy import sparse
    from scipy.spatial import cKDTree

    x = np.asarray(x, dtype=float)
    radii = np.asarray(radii_m, dtype=float)
    n = len(x)
    pairs = np.array(sorted(cKDTree(x).query_pairs((2 + activation) * radii.max())), dtype=int)
    pairs = pairs.reshape(-1, 2)
    stokes = radii if drag_radii_m is None else np.asarray(drag_radii_m, dtype=float)
    rows, cols, vals = [np.arange(3 * n)], [np.arange(3 * n)], [np.repeat(stokes / radius, 3)]
    i, j = pairs[:, 0], pairs[:, 1]
    dx = x[j] - x[i]
    d = np.linalg.norm(dx, axis=1)
    if np.any(d <= 0):
        raise ValueError("Coincident centers are not a valid contact normal")
    radius_sum = radii[i] + radii[j]
    e = (d - radius_sum) / (0.5 * radius_sum)
    keep = e < activation
    i, j, dx, d, e = i[keep], j[keep], dx[keep], d[keep], e[keep]
    nrm = dx / d[:, None]
    k1, k2, k3 = lubrication_terms(radii[i], radii[j])

    def phi(v):
        return k1 / v - k2 * np.log(v) - k3 * v * np.log(v)

    c = (radii[i] / radius) * (0.5 * (phi(np.maximum(e, floor)) - phi(activation)))
    blocks = c[:, None, None] * nrm[:, :, None] * nrm[:, None, :]
    axis = np.arange(3)
    for a, b, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
        r = np.broadcast_to(3 * a[:, None, None] + axis[None, :, None], blocks.shape)
        k = np.broadcast_to(3 * b[:, None, None] + axis[None, None, :], blocks.shape)
        rows.append(r.ravel())
        cols.append(k.ravel())
        vals.append((sign * blocks).ravel())
    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n)
    ).tocsc()
    return dict(A=A, pairs=np.column_stack((i, j)), normals=nrm, coefficients=c)


def body_drag_force(x, force, radii_m, drag_radii_m, walls=None):
    """Extra force (n x 3, N) that makes every connected block of particles translate as one solid body
    (run switch cluster_drag = "body", 2026-12-13: verification test of the whole-cluster drag; off by default).

    Without it every particle has its own Stokes drag 6 pi mu drag_radii_m, so a block pulled by a net force F
    moves at F / (6 pi mu sum(drag_radii_m)): the liquid is taken to pass freely through the block. A block that
    carries the liquid between its particles along moves at F / (6 pi mu r_body) instead.
    Blocks: particles whose centres are closer than BODY_LINK_OVER_SUM times the sum of their contact radii
    radii_m, joined into connected blocks (a lone particle is a block of one).
    r_body: sqrt(5) times the geometric mean of the three principal standard deviations of the block's centres
    (a uniformly filled ball: its radius), and at least the radius of the sphere that has the summed volume of
    the block's particles (lone particles, pairs, flat or thin blocks).
    The extra force on particle i is drag_radii_m[i] F (1 / r_body - 1 / sum(drag_radii_m)). With each
    particle's own drag this adds the same velocity to every particle of the block: the motion of the particles
    relative to each other stays as it was, only the common translation of the block changes.
    walls (normals, offsets; fluid side normals . x <= offsets): where a particle of the block has its surface
    closer than BODY_WALL_GAP_OVER_RADIUS times its radius to a wall, the part of the block's added velocity
    that points into that wall is left out. A block resting on a wall cannot move into it as a whole; the
    particles' own forces press it against the wall as before.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    x = np.asarray(x, dtype=float)
    radii = np.asarray(radii_m, dtype=float)
    drag = np.asarray(drag_radii_m, dtype=float)
    n = len(x)
    pairs = cKDTree(x).query_pairs(BODY_LINK_OVER_SUM * 2 * radii.max(), output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    linked = np.linalg.norm(x[j] - x[i], axis=1) < BODY_LINK_OVER_SUM * (radii[i] + radii[j])
    graph = coo_matrix((np.ones(np.count_nonzero(linked)), (i[linked], j[linked])), shape=(n, n))
    block = connected_components(graph, directed=False)[1]
    count = np.bincount(block)

    def summed(values):
        # per block: the sum of one number (n) or of one vector (n x 3) over its particles
        return np.stack([np.bincount(block, weights=column) for column in np.atleast_2d(values.T)], axis=-1)

    away = x - (summed(x) / count[:, None])[block]
    spread = np.zeros((len(count), 3, 3))
    np.add.at(spread, block, away[:, :, None] * away[:, None, :])
    # eigenvalues of a variance matrix are >= 0 up to rounding; clipped so that the square root is defined
    deviations = np.sqrt(np.clip(np.linalg.eigvalsh(spread / count[:, None, None]), 0.0, None))
    body_radius = np.maximum(np.sqrt(5) * np.cbrt(deviations.prod(axis=1)), np.cbrt(summed(radii**3)[:, 0]))
    # the velocity added to each block, times 6 pi mu
    added = summed(np.asarray(force, dtype=float)) * (1 / body_radius - 1 / summed(drag)[:, 0])[:, None]
    if walls is not None:
        normals, offsets = walls
        gaps = offsets[None, :] - x @ normals.T - radii[:, None]
        resting = np.zeros((len(count), len(offsets)), dtype=bool)
        np.logical_or.at(resting, block, gaps < BODY_WALL_GAP_OVER_RADIUS * radii[:, None])
        for w, normal in enumerate(normals):
            added -= np.where(resting[:, w], np.clip(added @ normal, 0.0, None), 0.0)[:, None] * normal
    return drag[:, None] * added[block]
