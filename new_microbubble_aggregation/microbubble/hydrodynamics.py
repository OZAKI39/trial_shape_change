"""Local pair-normal lubrication resistance; per-bubble Stokes drag outside the activation range.
body_drag_force() is the optional whole-cluster drag (run switch cluster_drag = "body", off by default).
interaction_force() is the optional flow coupling between particles (run switch cluster_drag = "rpy", "rpy_bonded" or
"rpy_bonded_turn", off by default).

sparse_resistance() is the resistance matrix of the pretraining tier. The frozen dense
resistance() it reproduces (same pairs, coefficients and blocks) was removed with the frozen
HF/LF path on 2026-11-06 (user decision; last in commit 03e0701).
"""

import math

import numba
import numpy as np

BODY_LINK_OVER_SUM = 1.25           # centres closer than this times the sum of the two contact radii: same block
BODY_WALL_GAP_OVER_RADIUS = 0.1     # surface closer to a wall than this times the own radius: the block rests on that wall
TUBE_RATIO_TOP = 0.8                # tube_factor: the fit holds up to this sphere diameter / tube diameter
TUBE_FACTOR_TOP = 10.0              # largest wall factor of a block (the tube formula is 16.7 at a ratio of 2/3 and rises fast)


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


def block_radii(x, radii_m, block):
    """Radius (m) of the solid sphere that stands for each block of particles; block: the block number of every
    particle. sqrt(5) times the geometric mean of the three principal standard deviations of the block's centres
    (a uniformly filled ball: its radius), and at least the radius of the sphere that has the summed volume of
    the block's particles (a lone particle: its own radius; pairs, flat or thin blocks)."""
    count = np.bincount(block)
    centre = np.stack([np.bincount(block, weights=column) for column in x.T], axis=-1) / count[:, None]
    away = x - centre[block]
    spread = np.zeros((len(count), 3, 3))
    np.add.at(spread, block, away[:, :, None] * away[:, None, :])
    # eigenvalues of a variance matrix are >= 0 up to rounding; clipped so that the square root is defined
    deviations = np.sqrt(np.clip(np.linalg.eigvalsh(spread / count[:, None, None]), 0.0, None))
    return np.maximum(np.sqrt(5) * np.cbrt(deviations.prod(axis=1)), np.cbrt(np.bincount(block, weights=radii_m**3)))


def tube_factor(ratio):
    """Drag of a sphere moving along the axis of a tube over its drag in open liquid (Haberman & Sayre 1958);
    ratio = sphere diameter / tube diameter. The fit holds up to TUBE_RATIO_TOP; larger ratios are taken as that."""
    q = np.minimum(ratio, TUBE_RATIO_TOP)
    return (1 - 0.75857 * q**5) / (1 - 2.1050 * q + 2.0865 * q**3 - 1.7068 * q**5 + 0.72603 * q**6)


def body_drag_force(x, force, radii_m, drag_radii_m, walls=None):
    """Extra force (n x 3, N) that makes every connected block of particles translate as one solid body
    (run switch cluster_drag = "body", 2026-12-13: verification test of the whole-cluster drag; off by default).

    Without it every particle has its own Stokes drag 6 pi mu drag_radii_m, so a block pulled by a net force F
    moves at F / (6 pi mu sum(drag_radii_m)): the liquid is taken to pass freely through the block. A block that
    carries the liquid between its particles along moves at F / (6 pi mu r_body) instead.
    Blocks: particles whose centres are closer than BODY_LINK_OVER_SUM times the sum of their contact radii
    radii_m, joined into connected blocks (a lone particle is a block of one).
    r_body: block_radii.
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

    body_radius = block_radii(x, radii, block)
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


@numba.njit(parallel=True, cache=True)
def flow_velocity_pairs(x, a, driving):
    """6 pi mu times the velocity (n x 3) of spheres at x (n x 3, m) with radii a (m) under the forces `driving`
    (n x 3, N): each sphere's own term driving_i / a_i plus the flow set up by every other sphere, the
    Rotne-Prager-Yamakawa sum written out in interaction_force's docstring.

    One compiled loop over the pairs that adds as it goes (2026-12-15). Before, the same sum was written with dense
    arrays (two n x n x 3 and about six n x n, some 170 MB for 1332 particles, rebuilt at every substep), and moving
    those numbers took most of interaction_force's time. The formula is unchanged; the results differ from the dense
    form by rounding only (the order of the additions).
    The sum over j of one sphere runs in order inside one thread, so the result does not depend on the number of
    Numba threads (set by the caller; batch runs use one).
    """
    n = x.shape[0]
    out = np.empty((n, 3))
    for i in numba.prange(n):
        vx, vy, vz = driving[i, 0] / a[i], driving[i, 1] / a[i], driving[i, 2] / a[i]
        for j in range(n):
            if j == i:
                continue
            dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            r = max(d, a[i] + a[j])                     # closer than touching: taken as just touching
            squares = a[i] * a[i] + a[j] * a[j]
            same = 0.75 / r * (1.0 + squares / (3.0 * r * r))       # the part along f_j
            along = 0.75 / r * (1.0 - squares / (r * r))            # the part along the line of centres
            dot = (dx * driving[j, 0] + dy * driving[j, 1] + dz * driving[j, 2]) / d
            vx += same * driving[j, 0] + along * dot * dx / d
            vy += same * driving[j, 1] + along * dot * dy / d
            vz += same * driving[j, 2] + along * dot * dz / d
        out[i, 0], out[i, 1], out[i, 2] = vx, vy, vz
    return out


def interaction_force(x, force, radii_m, drag_radii_m, walls=None, bond_gap_m=None, turning=False, wall_strength=0.0,
                      channel_height_m=None):
    """Extra force (n x 3, N) that gives every particle the velocity it has when the flow set up by all the other
    particles is counted (run switch cluster_drag = "rpy", "rpy_bonded" or "rpy_bonded_turn", 2026-12-14; off by default).

    Without it every particle moves at force / (6 pi mu drag_radii_m) as if it were alone in the liquid. Here the
    velocity is that of spheres of radii radii_m (the contact radii) under `force` with the Rotne-Prager-Yamakawa
    mobility of unequal, non-overlapping spheres i, j at distance r (unit vector e from j to i):
        6 pi mu v_i = f_i / a_i + sum_j (3 / (4 r)) [(1 + (a_i^2 + a_j^2) / (3 r^2)) f_j + (1 - (a_i^2 + a_j^2) / r^2) (e . f_j) e]
    Pairs closer than touching are taken as just touching (r = a_i + a_j, direction as it is).
    The extra force is drag_radii_m v (times 6 pi mu) - force: with each particle's own Stokes drag
    6 pi mu drag_radii_m the contact step then moves a particle without contacts at exactly this velocity.
    One rule for the translation of a block and for its deformation, and no blocks: a particle that comes loose
    keeps its speed (body_drag_force changes the drag the moment a link opens).
    walls (normals, offsets; fluid side normals . x <= offsets): for a particle whose surface is closer than
    BODY_WALL_GAP_OVER_RADIUS times its radius to a wall, the part of its extra force that points into that
    wall is left out (first version, the same idea as in body_drag_force).
    Approximations: (1) with contacts the contact step still shares out the displacements by each particle's own
    drag; the full resistance matrix is not given to the contact solver. (2) The extra force therefore scales up
    the contact forces while the adhesion force keeps its size. (3) Only the far-field coupling through the
    liquid; the lubrication of near-touching pairs stays in sparse_resistance.
    bond_gap_m (run switch cluster_drag = "rpy_bonded": the adhesion range; None with "rpy"): the treatment of
    approximation (2). A force balance held by contacts, adhesion or a wall sets up no flow, but the extra
    force above is computed from the applied forces alone, without the reactions. Three things then go wrong in
    a packed cluster. The squeeze of a trap asks for a flow (in along the squeeze, out sideways) that only the
    adhesion force is left to resist. The adhesion forces themselves, equal and opposite inside the cluster and
    about 230 pN per particle, drive a flow whose mean over a lopsided cluster is not zero: without sound the
    cluster moved by itself at up to 340 um/s. And a cluster lying against the channel ceiling is pressed flat
    by its own buoyancy multiplied by the flow coupling (in 0.1 s without sound, clusters 35-72 um thick became
    20-25 um thick; 2026-12-14).
    With bond_gap_m, particles whose surfaces are closer than bond_gap_m are bonded and joined into connected
    blocks, and a block is rigid as far as the flow goes:
      - only the summed force of a block drives the flow: it is shared out among the block's particles in
        proportion to their own drag drag_radii_m, so forces that cancel inside the block (adhesion, the
        squeezing part of the sound force) set up no flow;
      - a block rests on a wall when one of its particles is closer to it than BODY_WALL_GAP_OVER_RADIUS times
        its radius; the part of the block's summed force that points into that wall is carried by the wall and
        drives no flow either;
      - the summed extra force of a block is shared out in the same proportion: the block gets one added
        velocity (the drag-weighted mean of the added velocities of its particles), and the part of it that
        points into a wall the block rests on is left out, as in body_drag_force.
    The motion of a block's particles relative to each other is then what it is without the switch (each
    particle's own force over its own drag), and a block under one force moves like the solid sphere of T1.
    A particle without a bonded neighbour is a block of one: its own force, its own extra force, the wall rule
    of the plain switch. The price: a particle that leaves a block changes from the block's added velocity to
    its own.
    turning (run switch cluster_drag = "rpy_bonded_turn", 2026-12-14; only with bond_gap_m): with the rule above
    only the translation of a block is that of a solid body; its turning is still each particle's own force over
    its own drag (about a vertical axis 0.12-0.32 times the turning of the rigid block, on 27 packed starts).
    With turning, "rigid" includes the rotation. Inside every block of three or more particles
      - the force that drives the flow is drag_radii_m times the rigid-body fit (drag-weighted mean velocity +
        turning about the block's drag centre, least squares with the drag as weight) of the particles' own
        velocities force / drag_radii_m, so the torque on a block drives flow as its summed force does;
      - the velocity that comes out of the flow is fitted in the same way, and the extra force is drag_radii_m
        times that fit minus the driving force: the block gets one added translation and one added turning;
      - a block resting on one wall keeps only the turning about that wall's normal, a block resting on two or
        more walls does not turn; the parts pointing into a wall are left out as before.
    Blocks of one or two particles only translate, as without turning.
    wall_strength, channel_height_m (run switch wall_strength, 2026-12-14; only with bond_gap_m; 0 = off): the
    coupling above is that of open liquid, the channel is only channel_height_m high, and a block that fills a
    good part of that height moves more slowly than in open liquid. With wall_strength s, the rigid motion of
    every block (its one added velocity; with turning its translation and turning) is divided by
        1 + s (K - 1),   K = min(tube_factor(block diameter / channel_height_m), TUBE_FACTOR_TOP),
    block diameter = 2 block_radii (a lone particle: its own contact diameter). The motion of a block's
    particles relative to each other is not changed. K is the factor of a sphere on the axis of a round tube;
    the channel is rectangular, the clusters lie against its ceiling and are no solid spheres, so K only gives
    how the slowing grows with size and s (drawn per run by the sample generator) carries the unknown strength.
    A loose cluster whose particles are not bonded is slowed particle by particle only.
    Cost: grows with n^2, in one compiled loop over the pairs (flow_velocity_pairs; no n x n arrays since
    2026-12-15: the bonded pairs are found with a neighbour search). Meant for grouped runs of up to about two
    thousand particles.
    """
    x = np.ascontiguousarray(x, dtype=float)
    a = np.ascontiguousarray(radii_m, dtype=float)
    f = np.asarray(force, dtype=float)
    drag = np.asarray(drag_radii_m, dtype=float)

    def flow_velocity(driving):
        # velocity times 6 pi mu: the particle's own term + the flow set up by every other particle
        return flow_velocity_pairs(x, a, np.ascontiguousarray(driving))

    resting = None
    if walls is not None:
        normals, offsets = walls
        resting = offsets[None, :] - x @ normals.T - a[:, None] < BODY_WALL_GAP_OVER_RADIUS * a[:, None]   # particle x wall
    if bond_gap_m is not None:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        # The tree only narrows the search to pairs that can be bonded at all (no pair of surfaces closer than
        # bond_gap_m has its centres further apart than this); the rule itself is evaluated on those pairs, in
        # both orders of subtraction as the dense n x n form did, so the blocks are the same as before.
        near = cKDTree(x).query_pairs((2 * a.max() + bond_gap_m) * (1 + 1e-9), output_type="ndarray")
        i, j = near[:, 0], near[:, 1]
        distance = np.linalg.norm(x[i] - x[j], axis=1)
        bonded = (distance - a[i] - a[j] < bond_gap_m) | (distance - a[j] - a[i] < bond_gap_m)
        i, j = i[bonded], j[bonded]
        links = csr_matrix((np.ones(2 * len(i), bool), (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(len(a), len(a)))
        block = connected_components(links, directed=False)[1]
        block_drag = np.bincount(block, weights=drag)
        slow = None          # particle x 1: what the rigid motion of the particle's block is divided by
        if wall_strength:
            factor = np.minimum(tube_factor(2 * block_radii(x, a, block) / channel_height_m), TUBE_FACTOR_TOP)
            slow = (1 + wall_strength * (factor - 1))[block][:, None]
        if turning:
            centre = np.stack([np.bincount(block, weights=drag * column) for column in x.T], axis=-1) / block_drag[:, None]
            arm = x - centre[block]
            turning_blocks = np.flatnonzero(np.bincount(block) >= 3)
            on_wall = None       # block x wall: the block rests on this wall
            if walls is not None:
                on_wall = np.stack([np.bincount(block, weights=column) > 0 for column in resting.T], axis=-1)

            def rigid(velocity):
                # the rigid-body motion closest to `velocity` inside every block (weights: each particle's drag):
                # the mean velocity, and for blocks of three or more particles the turning about the drag centre
                mean = np.stack([np.bincount(block, weights=drag * column) for column in velocity.T], axis=-1) / block_drag[:, None]
                fitted = mean[block].copy()
                for b in turning_blocks:
                    inside = block == b
                    weight, lever, relative = drag[inside], arm[inside], velocity[inside] - mean[b]
                    inertia = (weight[:, None, None] * ((lever**2).sum(axis=1)[:, None, None] * np.eye(3)
                                                        - lever[:, :, None] * lever[:, None, :])).sum(axis=0)
                    # pinv: a block whose particles lie on one line has no turning about that line
                    turn = np.linalg.pinv(inertia) @ (weight[:, None] * np.cross(lever, relative)).sum(axis=0)
                    if on_wall is not None and on_wall[b].any():
                        # a block lying on a wall turns only about that wall's normal; held by two walls it does not turn
                        held_by = normals[on_wall[b]]
                        turn = held_by[0] * (held_by[0] @ turn) if len(held_by) == 1 else np.zeros(3)
                    fitted[inside] += np.cross(turn, lever)
                return fitted

            def off_walls(values):
                # without the part that points into a wall the particle's block rests on
                if on_wall is not None:
                    for w, normal in enumerate(normals):
                        values = values - np.where(on_wall[block, w], np.clip(values @ normal, 0.0, None), 0.0)[:, None] * normal
                return values

            f = off_walls(drag[:, None] * rigid(f / drag[:, None]))   # the part of the forces that moves each block as a rigid body
            moved = rigid(flow_velocity(f))
            if slow is not None:
                moved = moved / slow
            return off_walls(drag[:, None] * moved - f)

        def shared(values):
            # every particle's share, in proportion to its own drag, of its block's summed vector
            summed = np.stack([np.bincount(block, weights=column) for column in values.T], axis=-1)
            return drag[:, None] * (summed / block_drag[:, None])[block]

        f = shared(f)   # a bonded block is rigid for the flow: only its summed force drives it
        if walls is not None:
            # a block rests on a wall when one of its particles does; what the wall carries drives no flow
            resting = np.stack([np.bincount(block, weights=column) > 0 for column in resting.T], axis=-1)[block]
            for w, normal in enumerate(normals):
                f = f - np.where(resting[:, w], np.clip(f @ normal, 0.0, None), 0.0)[:, None] * normal
    extra = drag[:, None] * flow_velocity(f) - f
    if bond_gap_m is not None:
        extra = shared(extra)
        if slow is not None:
            extra = (extra + f) / slow - f      # extra + f: each particle's drag times the one velocity of its block
    if walls is not None:
        for w, normal in enumerate(normals):
            extra -= np.where(resting[:, w], np.clip(extra @ normal, 0.0, None), 0.0)[:, None] * normal
    return extra
