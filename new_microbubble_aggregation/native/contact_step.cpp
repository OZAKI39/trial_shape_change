// Pretraining-tier contact step, compiled: the same computation as
// hydrodynamics.sparse_resistance() followed by contact.sparse_sequential_step() with policy
// tier "pretrain", in one call (microbubble.contact.CompiledContactStep, ctypes).
//
// Since 2026-11-07 bubbles differ in size: radii holds the radius of every bubble, R (radius)
// is the reference radius that scales displacements and the drag; gaps are d - R_i - R_j.
// With every radius equal to R the step is the same as before bit for bit.
// Since 2026-12-06 (comparison of grouped bubbles, user decision) a particle may stand for a group of bubbles:
// drag_radii, when given, holds the radius that sets each particle's Stokes drag (the sum of the radii of the
// group's bubbles: in this model every bubble has its own drag, so a group moving as one has the sum), while radii
// stays the contact radius. Null: the drag goes by radii, the step is the same as before bit for bit.
// 1. Resistance matrix A: Stokes drag R_i / R of every bubble on the diagonal plus c n n^T pair
//    blocks for every pair with xi = 2 gap / (R_i + R_j) < 0.1 (same pairs and lubrication
//    formula, for two unequal spheres).
// 2. Sparse Cholesky factor of A; free displacement s_free = A^-1 b, b = dt F / (zeta R).
// 3. Candidate pairs: centre distance <= R_i + R_j + 2 x (largest free displacement) + 0.5R, in
//    sorted (i, j) order as contact.pairs_within() gives them.
// 4. Up to max_sequential_qp linearizations: the constraints B s + gap >= 0 at the current
//    point; the free displacement if it violates none, otherwise the QP
//    min 1/2 s'As - b's, B s + gap >= 0 solved by DAQP (contact_ldp() of native/daqp_qp.cpp,
//    compiled into the same library) in its least-distance form, built from the sparse factor
//    of step 2 (see the solve below). Warm start: the pairs active in the previous DAQP solve
//    of the run (warm_pairs in, active_pairs_out out; the caller keeps them from step to step)
//    start in its working set.
//    OSQP instead of DAQP (2026-11-12, stage 1 of docs/STAGE1-CONTACT.pdf, run config
//    "contact_qp_solver": "osqp"): the same QP handed to OSQP in sparse form, without the dense
//    least-distance matrices (native/osqp_contact_solver.cpp, only in the library built with
//    CONTACT_WITH_OSQP; the caller passes its solver object, null for DAQP).
//    ProxQP instead (2026-11-12, stage 2 of docs/STAGE2-CONTACT.pdf, "contact_qp_solver": "proxqp"): the same
//    sparse QP handed to ProxSuite's ProxQP (native/proxqp_contact_solver.cpp, only with CONTACT_WITH_PROXQP).
//    QPALM instead (2026-11-14, stage 3 of docs/STAGE3 - GLOBAL.md, "contact_qp_solver": "qpalm"): the same sparse
//    QP handed to QPALM 1.3 (native/qpalm_contact_solver.cpp, only with CONTACT_WITH_QPALM).
// Channel walls (2026-11-13, user decision: buoyancy, and the trunk's four walls as hard contacts): planes
// n_w . x <= c_w bounding the fluid. Every bubble near a wall gets a constraint row like a pair row with a fixed
// partner (j = -1 - w: (B s)_k = -n_w . s_i, gap c_w - n_w . x_i - R_i) and, within the lubrication range, a
// sphere-plane lubrication block in the resistance matrix (Cox & Brenner 1967, singular part 1/e - ln(e)/5,
// e = gap / R_i, in units of 6 pi mu R_i, from the same activation and floor as the pairs). Rows are listed per
// bubble i: its walls (j ascending), then its pairs (j > i), so they stay sorted by (i, j). Without walls the
// step is the same as before.
// 5. The same five gates with the pretraining-tier definitions (dual tolerance scaled with the
//    force scale, correction = largest actual displacement), the same stop rule, then the
//    CANDIDATE_COVERAGE check.
// Narrow candidate list (2026-12-15, run switch "contact_candidates": "relative", argument relative_candidates;
// off by default: the step is then the same as before bit for bit). The list of step 3 goes by the fastest bubble
// of the whole field, so one fast bubble widens the list of every pair; in a cluster that moves as one most of
// these pairs cannot meet, yet the QP solver has to carry all of them (the low-tone steps: 20 to 50 times more
// rows than active contacts). With the switch on the list of step 3 stays as the safety list (ILLEGAL_INITIAL,
// the gates and CANDIDATE_COVERAGE are evaluated on it as before), but only the rows that can meet by their own
// relative free displacement are handed to the solver: a pair with gap <= R x |free_i - free_j| + 0.5R, a wall
// row with gap <= R x |free_i| + 0.5R (free in units of R; a subset of the safety list). After each solve every
// safety row that was left out is checked with the same linearized constraint, slack = R (B s + offset), against
// the tolerance of the LOCAL_QP gate (slack >= -primal_violation_m); the violated rows are added and the QP is
// solved again, warm-started by the solver as between steps. After three such refills that still leave a
// violated row, the whole safety list is handed over, which is the QP of the switch-off step. The QP is strictly
// convex (A is positive definite), so a solution of the narrow QP that satisfies every left-out row is the
// solution of the full QP: the result differs from the switch-off step by the solver's precision only.
// counts_out[4]: rows of the last QP solved in the step (0: none solved), counts_out[5]: refills in the step.
// Only the implementation differs from the Python step: Eigen's sparse Cholesky instead of
// SuperLU's LU (A is symmetric positive definite: same solution up to rounding).
// Until 2026-11-06 step 4 used the frozen active-set QP and handed steps where it failed back to
// the Python step (and its fallback solver); since then every constrained step goes to a QP
// solver (user decision: on dense three-dimensional contact networks the active set failed on
// almost every step): qpOASES at first, DAQP since the same day (about 3x faster on the same QPs,
// evidence/qpoases_contact_20261106/). Neighbour search is a plain double loop (fine for n up to
// a few hundred).
//
// Built once per source set, with native/daqp_qp.cpp and the DAQP sources, by
// microbubble.contact.cached_contact_library (g++, Eigen 3.4, DAQP 0.11).

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#ifdef CONTACT_WITH_OSQP
#include "osqp_contact_solver.h"
#endif
#ifdef CONTACT_WITH_PROXQP
#include "proxqp_contact_solver.h"
#endif
#ifdef CONTACT_WITH_QPALM
#include "qpalm_contact_solver.h"
#endif

using Eigen::MatrixXd;
using Eigen::VectorXd;
using SparseMatrix = Eigen::SparseMatrix<double>;
using Factor = Eigen::SimplicialLLT<SparseMatrix>;

namespace {

enum Status {
    STATUS_NO_CANDIDATES = 0,
    STATUS_UNCONSTRAINED = 1,
    STATUS_DAQP_SOLVED = 2,
    STATUS_DAQP_ITERATION_LIMIT = 3,
    STATUS_DAQP_FAILED = 4,
    STATUS_ILLEGAL_INITIAL = 5,
    STATUS_FACTOR_FAILED = 6,
    STATUS_OSQP_SOLVED = 7,
    STATUS_OSQP_NOT_SOLVED = 8,  // OSQP's status other than OSQP_SOLVED, or its set-up failed
    STATUS_PROXQP_SOLVED = 9,
    STATUS_PROXQP_NOT_SOLVED = 10,  // ProxQP's status other than PROXQP_SOLVED
    STATUS_QPALM_SOLVED = 11,
    STATUS_QPALM_NOT_SOLVED = 12,  // QPALM's status other than QPALM_SOLVED
};

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Policy values used by the step (same names as the policy keys; ctypes mirror in contact.py).
struct Policy {
    double hard_geometry_m;
    double contact_overlap_m;
    double mobility_residual_m;
    double primal_violation_m;
    double complementarity_equivalent_gap_m;
    double actual_geometry_complementarity_m;
    double force_residual_atol_N;
    double force_residual_rtol;
    double dual_negative_N;
    double contact_correction_m;
    int max_sequential_qp;
    int max_iterations;  // DAQP iteration limit (policy "daqp")
};

// The channel walls of a run: the fluid side of wall w is normal[3w..3w+2] . x <= offset[w] (unit outward
// normals, metres); count 0: no walls.
struct Walls {
    int count;
    const double* normal;
    const double* offset;

    // Gap between bubble surface and wall w (m)
    double gap(int w, const double* point, double r) const {
        const double* n = normal + 3 * w;
        return offset[w] - (n[0] * point[0] + n[1] * point[1] + n[2] * point[2]) - r;
    }
};

// Constraints of the candidate pairs at positions q: unit normals (i -> j) and gaps. A wall row has j = -1 - w
// and the wall's outward normal: the wall is a partner that does not move.
struct Constraints {
    std::vector<int> i, j;
    std::vector<double> nx, ny, nz, gap_m;

    int size() const { return static_cast<int>(i.size()); }

    // (B v)_k = n_k . (v_j - v_i), v_j = 0 for a wall
    VectorXd apply(const VectorXd& v) const {
        VectorXd out(size());
        for (int k = 0; k < size(); ++k) out[k] = row_dot(k, v.data());
        return out;
    }

    // B^T lam: pair forces scattered onto the bubbles, length 3n
    VectorXd transpose_apply(const VectorXd& lam, int n) const {
        VectorXd out = VectorXd::Zero(3 * n);
        for (int k = 0; k < size(); ++k) {
            const double f[3] = {lam[k] * nx[k], lam[k] * ny[k], lam[k] * nz[k]};
            for (int axis = 0; axis < 3; ++axis) {
                out[3 * i[k] + axis] -= f[axis];
                if (j[k] >= 0) out[3 * j[k] + axis] += f[axis];
            }
        }
        return out;
    }

    // Row k of B written into a zeroed dense row of length 3n
    void row_into(int k, double* column) const {
        const double normal[3] = {nx[k], ny[k], nz[k]};
        for (int axis = 0; axis < 3; ++axis) {
            column[3 * i[k] + axis] = -normal[axis];
            if (j[k] >= 0) column[3 * j[k] + axis] = normal[axis];
        }
    }

    // Row k of B times a dense vector of length 3n
    double row_dot(int k, const double* v) const {
        const int a = 3 * i[k];
        if (j[k] < 0) return -(nx[k] * v[a] + ny[k] * v[a + 1] + nz[k] * v[a + 2]);
        const int b = 3 * j[k];
        return nx[k] * (v[b] - v[a]) + ny[k] * (v[b + 1] - v[a + 1]) + nz[k] * (v[b + 2] - v[a + 2]);
    }
};

// contact.candidate_geometry()
Constraints candidate_geometry(const double* q, const std::vector<int>& pi, const std::vector<int>& pj,
                               const double* radii, const Walls& walls) {
    Constraints c;
    c.i = pi;
    c.j = pj;
    const int m = static_cast<int>(pi.size());
    c.nx.resize(m);
    c.ny.resize(m);
    c.nz.resize(m);
    c.gap_m.resize(m);
    for (int k = 0; k < m; ++k) {
        if (pj[k] < 0) {  // wall w = -1 - j
            const int w = -1 - pj[k];
            c.nx[k] = walls.normal[3 * w];
            c.ny[k] = walls.normal[3 * w + 1];
            c.nz[k] = walls.normal[3 * w + 2];
            c.gap_m[k] = walls.gap(w, q + 3 * pi[k], radii[pi[k]]);
            continue;
        }
        const double dx = q[3 * pj[k]] - q[3 * pi[k]];
        const double dy = q[3 * pj[k] + 1] - q[3 * pi[k] + 1];
        const double dz = q[3 * pj[k] + 2] - q[3 * pi[k] + 2];
        const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        c.nx[k] = dx / d;
        c.ny[k] = dy / d;
        c.nz[k] = dz / d;
        c.gap_m[k] = d - (radii[pi[k]] + radii[pj[k]]);
    }
    return c;
}

// hydrodynamics.lubrication_terms(): twice the coefficients of the singular part of X11A for two
// unequal spheres (Jeffrey & Onishi 1984), in units of 6 pi mu r_i; lambda = r_j / r_i.
struct Lubrication {
    double k1, k2, k3;
    Lubrication(double radius_i, double radius_j) {
        const double lam = radius_j / radius_i;
        const double cube = (1 + lam) * (1 + lam) * (1 + lam);
        k1 = 2 * (2 * lam * lam / cube);
        k2 = 2 * (lam * (1 + 7 * lam + lam * lam) / (5 * cube));
        k3 = 2 * ((1 + 18 * lam - 29 * std::pow(lam, 2) + 18 * std::pow(lam, 3) + std::pow(lam, 4)) / (42 * cube));
    }
    double phi(double v) const { return k1 / v - k2 * std::log(v) - k3 * v * std::log(v); }
};

// Singular part of the normal resistance of a sphere near a plane wall in units of 6 pi mu r, e = gap / r
// (Cox & Brenner 1967: a/h + ln(a/h) / 5 + O(1)); the wall counterpart of Lubrication::phi / 2.
double wall_lubrication(double e) { return 1.0 / e - 0.2 * std::log(e); }

// hydrodynamics.sparse_resistance(): Stokes drag R_i / R on the diagonal plus c n n^T pair blocks
// for xi = 2 gap / (R_i + R_j) < activation; with walls also c n_w n_w^T on the bubble's own block for
// e = gap / R_i < activation (2026-11-13). drag_radii (2026-12-06): the radius of each particle's Stokes drag
// when it differs from its contact radius (a group of bubbles), null otherwise; the lubrication blocks go by the
// contact radii in both cases.
SparseMatrix resistance(int n, const double* x, const double* radii, const double* drag_radii, double radius,
                        const Walls& walls) {
    const double activation = 0.1, floor_ = 0.001;
    const double largest = *std::max_element(radii, radii + n);
    const double reach2 = std::pow((2 + activation) * largest, 2);
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(3 * n + 64 * n);
    const double* stokes = drag_radii ? drag_radii : radii;
    for (int a = 0; a < 3 * n; ++a) t.emplace_back(a, a, stokes[a / 3] / radius);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > reach2) continue;
            const double d = std::sqrt(d2);
            const double radius_sum = radii[i] + radii[j];
            const double e = (d - radius_sum) / (0.5 * radius_sum);
            if (!(e < activation)) continue;
            const Lubrication lub(radii[i], radii[j]);
            const double c = (radii[i] / radius) * (0.5 * (lub.phi(std::max(e, floor_)) - lub.phi(activation)));
            const double normal[3] = {dx / d, dy / d, dz / d};
            for (int r = 0; r < 3; ++r) {
                for (int s = 0; s < 3; ++s) {
                    const double block = c * normal[r] * normal[s];
                    t.emplace_back(3 * i + r, 3 * i + s, block);
                    t.emplace_back(3 * j + r, 3 * j + s, block);
                    t.emplace_back(3 * i + r, 3 * j + s, -block);
                    t.emplace_back(3 * j + r, 3 * i + s, -block);
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int w = 0; w < walls.count; ++w) {
            const double e = walls.gap(w, x + 3 * i, radii[i]) / radii[i];
            if (!(e < activation)) continue;
            const double c = (radii[i] / radius) * (wall_lubrication(std::max(e, floor_)) - wall_lubrication(activation));
            const double* normal = walls.normal + 3 * w;
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) t.emplace_back(3 * i + r, 3 * i + s, c * normal[r] * normal[s]);
        }
    }
    SparseMatrix A(3 * n, 3 * n);
    A.setFromTriplets(t.begin(), t.end());  // duplicate entries are summed, as in the COO -> CSC
    return A;
}

// A Status that a QP solver returns when it solved its problem
bool qp_solved(int status) {
    return status == STATUS_DAQP_SOLVED || status == STATUS_OSQP_SOLVED || status == STATUS_PROXQP_SOLVED ||
           status == STATUS_QPALM_SOLVED;
}

// Largest per-bubble norm of scale * v (v of length 3n)
double max_bubble_norm(const VectorXd& v, double scale) {
    double best = 0.0;
    for (int b = 0; b < v.size() / 3; ++b) best = std::max(best, scale * v.segment<3>(3 * b).norm());
    return best;
}

// Candidate rows of a step (step 3 above; distance <= cutoff, as contact.pairs_within), sorted by (i, j): before
// the pairs of bubble i its walls within the same margin (gap <= 2 x reach + 0.5R), j = -1 - w ascending.
// candidate (n x n) and wall_candidate (n x walls) mark them for the CANDIDATE_COVERAGE check.
void find_candidates(int n, const double* x, const double* radii, double radius, const Walls& walls, double reach,
                     std::vector<int>& pi, std::vector<int>& pj, std::vector<bool>& candidate,
                     std::vector<bool>& wall_candidate) {
    candidate.assign(static_cast<size_t>(n) * n, false);
    wall_candidate.assign(static_cast<size_t>(n) * walls.count, false);
    for (int i = 0; i < n; ++i) {
        for (int w = walls.count - 1; w >= 0; --w) {
            if (walls.gap(w, x + 3 * i, radii[i]) <= 2 * reach + 0.5 * radius) {
                wall_candidate[static_cast<size_t>(i) * walls.count + w] = true;
                pi.push_back(i);
                pj.push_back(-1 - w);
            }
        }
        for (int j = i + 1; j < n; ++j) {
            const double cutoff = (radii[i] + radii[j]) + 2 * reach + 0.5 * radius;
            const double dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
            if (dx * dx + dy * dy + dz * dz <= cutoff * cutoff) {
                candidate[static_cast<size_t>(i) * n + j] = true;
                pi.push_back(i);
                pj.push_back(j);
            }
        }
    }
}

}  // namespace

extern "C" {

// native/daqp_qp.cpp (same library)
int contact_ldp(int n, int m, const double* M, const double* d, const int* guess, int* iterations,
                double* w, double* lam, int* active);

// One contact step. x, force and positions_out are n x 3 arrays (row major, metres and newtons).
// gates_out[0..5]: LOCAL_QP_PASS, TRUE_GEOMETRY_PASS, TRUE_GAP_COMPLEMENTARITY_PASS,
// CONTACT_REACTION_BALANCE_PASS, CONTACT_CORRECTION, CANDIDATE_COVERAGE (1 pass, 0 fail,
// -1 not evaluated). counts_out[0..5]: candidate pairs (walls included), active pairs (reaction above
// dual_negative_N, walls included), linearizations, active wall contacts, rows of the last QP solved in the step
// (0 when none was solved; without relative_candidates the candidate pairs), refills of the narrow list (0 without
// relative_candidates). relative_candidates: 1 hands the solver the narrow list (see the top of this file), 0 every
// candidate row as before. n_walls, wall_normals (n_walls x 3),
// wall_offsets (n_walls): the walls (struct Walls; 0 walls: none). Warm start of DAQP: warm_pairs (warm_count pairs i, j; j < 0 a wall)
// in; active_pairs_out (room for every pair) and *active_count_out out, the pairs active in the
// last DAQP solve of this step (*active_count_out = -1 when DAQP was not called);
// *iterations_out: DAQP (or OSQP) iterations of this step. Returns a Status.
// osqp: the run's OsqpContactSolver (osqp_contact_new) to solve the QP with OSQP, null otherwise;
// proxqp: the run's ProxqpContactSolver (proxqp_contact_new) to solve it with ProxQP, null otherwise;
// qpalm: the run's QpalmContactSolver (qpalm_contact_new) to solve it with QPALM, null otherwise (all null: DAQP).
// times_out[0..3]: seconds spent on the constrained QP of this step: building its input (DAQP:
// the dense least-distance matrices; OSQP / ProxQP / QPALM: the sparse matrices), set-up, update, solving
// (DAQP, OSQP, ProxQP or QPALM); 0 when no QP was solved. qp_info_out[0..2]: the sparse solver set up
// again (1) or updated (0), its status (OSQP's or QPALM's status_val; ProxQP: 1 solved, 0 not), OSQP's
// status_polish; -1 when no sparse solver was called.
int contact_step(int n, const double* x, const double* force, const double* radii, const double* drag_radii,
                 double radius, double zeta, double dt, int n_walls, const double* wall_normals, const double* wall_offsets,
                 const Policy* p, double* positions_out, int* gates_out, int* counts_out,
                 const int* warm_pairs, int warm_count, int* active_pairs_out, int* active_count_out,
                 int* iterations_out, void* osqp, void* proxqp, void* qpalm, double* times_out, int* qp_info_out,
                 int relative_candidates) {
    const int dim = 3 * n;
    for (int g = 0; g < 6; ++g) gates_out[g] = -1;
    for (int c = 0; c < 6; ++c) counts_out[c] = 0;
    for (int c = 0; c < 4; ++c) times_out[c] = 0.0;
    const Walls walls{n_walls, wall_normals, wall_offsets};
    for (int c = 0; c < 3; ++c) qp_info_out[c] = -1;
    *active_count_out = -1;
    *iterations_out = 0;

    // Free displacement
    const SparseMatrix A = resistance(n, x, radii, drag_radii, radius, walls);
    const Factor factor(A);
    if (factor.info() != Eigen::Success) return STATUS_FACTOR_FAILED;
    VectorXd b(dim);
    for (int a = 0; a < dim; ++a) b[a] = dt * force[a] / (zeta * radius);
    const VectorXd free = factor.solve(b);
    const double reach = max_bubble_norm(free, radius);

    // Candidate pairs and walls (find_candidates)
    std::vector<int> pi, pj;
    std::vector<bool> candidate, wall_candidate;
    find_candidates(n, x, radii, radius, walls, reach, pi, pj, candidate, wall_candidate);
    const int m = static_cast<int>(pi.size());
    if (m == 0) {
        for (int a = 0; a < dim; ++a) positions_out[a] = x[a] + radius * free[a];
        return STATUS_NO_CANDIDATES;
    }
    counts_out[0] = m;
    const Constraints initial = candidate_geometry(x, pi, pj, radii, walls);
    for (int k = 0; k < m; ++k)
        if (initial.gap_m[k] < -p->hard_geometry_m) return STATUS_ILLEGAL_INITIAL;

    // Rows handed to the QP solver: every candidate row, or with relative_candidates the rows that can meet by
    // their own relative free displacement (the narrow list; rows found violated after a solve are added below)
    std::vector<char> handed(m, 1);
    if (relative_candidates) {
        for (int k = 0; k < m; ++k) {
            Eigen::Vector3d approach = free.segment<3>(3 * pi[k]);
            if (pj[k] >= 0) approach -= free.segment<3>(3 * pj[k]);
            handed[k] = initial.gap_m[k] <= radius * approach.norm() + 0.5 * radius;
        }
    }

    // Linearize at q, solve, check the gates; again at the new point while only geometry fails
    const VectorXd x0 = Eigen::Map<const VectorXd>(x, dim);
    VectorXd q = x0, s, lam, y;
    int status = STATUS_UNCONSTRAINED;
    double force_max = 0.0;
    for (int bubble = 0; bubble < n; ++bubble)
        force_max = std::max(force_max, Eigen::Map<const Eigen::Vector3d>(force + 3 * bubble).norm());
    int iteration = 0;
    // The QP of one linearization for the rows W with offsets w_offset (every candidate row, or the rows handed
    // over with relative_candidates): min 1/2 s'As - b's, W s + w_offset >= 0. Writes the displacement and the
    // multipliers of these rows and returns the solver's Status (qp_solved() tells whether it solved the QP).
    const auto solve_rows = [&](const Constraints& W, const VectorXd& w_offset, VectorXd& s_out, VectorXd& lam_out) -> int {
        const int rows = W.size();
        if (osqp != nullptr) {
#ifdef CONTACT_WITH_OSQP
            // The same QP in sparse form (P = A, C = W), solved by OSQP; see osqp_contact_solver.h
            OsqpContactInfo info;
            const int code = static_cast<OsqpContactSolver*>(osqp)->solve(A, b, W.i, W.j, W.nx, W.ny, W.nz, w_offset,
                                                                         s_out, lam_out, info);
            times_out[0] += info.build_s;
            times_out[1] += info.setup_s;
            times_out[2] += info.update_s;
            times_out[3] += info.solve_s;
            qp_info_out[0] = info.rebuilt;
            qp_info_out[1] = code;
            qp_info_out[2] = info.polish;
            *iterations_out += info.iterations;
            return code == OSQP_SOLVED ? STATUS_OSQP_SOLVED : STATUS_OSQP_NOT_SOLVED;
#endif
        } else if (proxqp != nullptr) {
#ifdef CONTACT_WITH_PROXQP
            // The same sparse QP solved by ProxQP; see proxqp_contact_solver.h
            ProxqpContactInfo info;
            const int solved = static_cast<ProxqpContactSolver*>(proxqp)->solve(A, b, W.i, W.j, W.nx, W.ny, W.nz,
                                                                               w_offset, s_out, lam_out, info);
            times_out[0] += info.build_s;
            times_out[1] += info.setup_s;
            times_out[2] += info.update_s;
            times_out[3] += info.solve_s;
            qp_info_out[0] = info.rebuilt;
            qp_info_out[1] = info.status;
            *iterations_out += info.iterations;
            return solved ? STATUS_PROXQP_SOLVED : STATUS_PROXQP_NOT_SOLVED;
#endif
        } else if (qpalm != nullptr) {
#ifdef CONTACT_WITH_QPALM
            // The same sparse QP solved by QPALM; see qpalm_contact_solver.h
            QpalmContactInfo info;
            const int code = static_cast<QpalmContactSolver*>(qpalm)->solve(A, b, W.i, W.j, W.nx, W.ny, W.nz, w_offset,
                                                                           s_out, lam_out, info);
            times_out[0] += info.build_s;
            times_out[1] += info.setup_s;
            times_out[2] += info.update_s;
            times_out[3] += info.solve_s;
            qp_info_out[0] = info.rebuilt;
            qp_info_out[1] = code;
            *iterations_out += info.iterations;
            return code == QPALM_SOLVED ? STATUS_QPALM_SOLVED : STATUS_QPALM_NOT_SOLVED;
#endif
        } else {
            const auto build_start = Clock::now();
            // min 1/2 s'As - b's, W s + offset >= 0 in least-distance form, from the sparse
            // factor A = P' L L' P (P: Eigen's fill-reducing permutation): z = L' P s,
            // z0 = L^-1 P b, M = W P' L^-T, w = z - z0, d = -offset - M z0; DAQP solves
            // min 1/2 |w|^2, M w >= d, then s = P' L^-T (w + z0). The multipliers are the QP's.
            // Mt = M' (dim x rows, column-major), whose storage is M row-major as DAQP takes it.
            MatrixXd Mt = MatrixXd::Zero(dim, rows);
            for (int k = 0; k < rows; ++k) W.row_into(k, Mt.col(k).data());
            Mt = factor.permutationP() * Mt;
            factor.matrixL().solveInPlace(Mt);
            VectorXd z0 = factor.permutationP() * b;
            factor.matrixL().solveInPlace(z0);
            const VectorXd d = -w_offset - Mt.transpose() * z0;
            // pair (i, j): i n + j; wall row (i, -1 - w): n n + i walls + w
            const auto key = [n, &walls](int i, int j) {
                return j >= 0 ? static_cast<size_t>(i) * n + j
                              : static_cast<size_t>(n) * n + static_cast<size_t>(i) * walls.count + (-1 - j);
            };
            std::vector<char> previous(static_cast<size_t>(n) * n + static_cast<size_t>(n) * walls.count, 0);
            if (*active_count_out >= 0) {  // a later solve of this step: start from this step's last solve
                for (int k = 0; k < *active_count_out; ++k)
                    previous[key(active_pairs_out[2 * k], active_pairs_out[2 * k + 1])] = 1;
            } else {  // pairs are matched by bubble index; others (e.g. of a larger state) match none
                for (int k = 0; k < warm_count; ++k)
                    if (warm_pairs[2 * k] < n && warm_pairs[2 * k + 1] < n && -1 - warm_pairs[2 * k + 1] < walls.count)
                        previous[key(warm_pairs[2 * k], warm_pairs[2 * k + 1])] = 1;
            }
            std::vector<int> guess(rows), active(rows);
            for (int k = 0; k < rows; ++k) guess[k] = previous[key(W.i[k], W.j[k])];
            VectorXd w(dim);
            lam_out.resize(rows);
            int iterations = p->max_iterations;
            times_out[0] += seconds_since(build_start);
            const auto solve_start = Clock::now();
            const int code = contact_ldp(dim, rows, Mt.data(), d.data(), guess.data(), &iterations,
                                         w.data(), lam_out.data(), active.data());
            times_out[3] += seconds_since(solve_start);
            VectorXd v = w + z0;
            factor.matrixU().solveInPlace(v);
            s_out = factor.permutationPinv() * v;
            *iterations_out += iterations;
            *active_count_out = 0;
            for (int k = 0; k < rows; ++k) {
                if (!active[k]) continue;
                active_pairs_out[2 * *active_count_out] = W.i[k];
                active_pairs_out[2 * *active_count_out + 1] = W.j[k];
                ++*active_count_out;
            }
            return code == 0 ? STATUS_DAQP_SOLVED : code == 1 ? STATUS_DAQP_ITERATION_LIMIT : STATUS_DAQP_FAILED;
        }
        return STATUS_UNCONSTRAINED;  // a solver object of a back end this library was built without: not reached
    };

    for (; iteration < p->max_sequential_qp; ++iteration) {
        const Constraints B = candidate_geometry(q.data(), pi, pj, radii, walls);
        const VectorXd offset = (Eigen::Map<const VectorXd>(B.gap_m.data(), m) + B.apply(x0 - q)) / radius;
        const VectorXd free_slack = B.apply(free) + offset;
        if (free_slack.minCoeff() >= 0) {
            s = free;
            lam = VectorXd::Zero(m);
            status = STATUS_UNCONSTRAINED;
        } else {
            // Solve with the rows handed over; with relative_candidates check the rows left out and refill
            for (int refills = 0;;) {
                const int rows = static_cast<int>(std::count(handed.begin(), handed.end(), 1));
                if (rows == m) {  // every candidate row: the QP of the step as it was before the switch
                    status = solve_rows(B, offset, s, lam);
                } else if (rows == 0) {  // nothing handed over yet: the free displacement, checked below
                    s = free;
                    status = STATUS_UNCONSTRAINED;
                } else {
                    Constraints W;
                    VectorXd w_offset(rows);
                    for (int k = 0; k < m; ++k) {
                        if (!handed[k]) continue;
                        w_offset[W.size()] = offset[k];
                        W.i.push_back(B.i[k]);
                        W.j.push_back(B.j[k]);
                        W.nx.push_back(B.nx[k]);
                        W.ny.push_back(B.ny[k]);
                        W.nz.push_back(B.nz[k]);
                    }
                    status = solve_rows(W, w_offset, s, lam);
                }
                if (rows > 0) {
                    counts_out[4] = rows;
                    if (!qp_solved(status)) {
                        for (int a = 0; a < dim; ++a) positions_out[a] = x[a];
                        return status;
                    }
                }
                if (rows == m) break;
                // The multipliers of the rows handed over, zero for the rest
                const VectorXd lam_rows = lam;
                lam = VectorXd::Zero(m);
                for (int k = 0, row = 0; k < m && rows > 0; ++k)
                    if (handed[k]) lam[k] = lam_rows[row++];
                // Rows left out that this displacement would press in (same tolerance as the LOCAL_QP gate)
                bool violated = false;
                for (int k = 0; k < m; ++k) {
                    if (handed[k] || radius * (B.row_dot(k, s.data()) + offset[k]) >= -p->primal_violation_m) continue;
                    handed[k] = 1;
                    violated = true;
                }
                if (!violated) break;
                ++counts_out[5];
                if (++refills > 3) std::fill(handed.begin(), handed.end(), 1);  // still violated: the whole list
            }
        }
        y = x0 + radius * s;
        const Constraints By = candidate_geometry(y.data(), pi, pj, radii, walls);
        const VectorXd slack = radius * (B.apply(s) + offset);
        const VectorXd reaction = (zeta * radius / dt) * lam;
        const VectorXd As = A * s;
        const VectorXd local_stat = As - b - B.transpose_apply(lam, n);
        const VectorXd true_stat = As - b - By.transpose_apply(lam, n);
        const double local_m = max_bubble_norm(factor.solve(local_stat), radius);
        const double local_N = max_bubble_norm(local_stat, zeta * radius / dt);
        const double true_m = max_bubble_norm(factor.solve(true_stat), radius);
        const double true_N = max_bubble_norm(true_stat, zeta * radius / dt);
        const double scale = std::max({force_max, reaction.cwiseAbs().maxCoeff(), 1e-18});
        const double force_tol = p->force_residual_atol_N + p->force_residual_rtol * scale;
        const double dual_tol = std::max(p->dual_negative_N, 1e-8 * scale);
        double primal = 0.0, dual = 0.0, comp = 0.0, truecomp = 0.0, overlap = 0.0;
        int active = 0, active_walls = 0;
        for (int k = 0; k < m; ++k) {
            primal = std::max(primal, -slack[k]);
            dual = std::max(dual, -reaction[k]);
            comp = std::max(comp, std::abs(reaction[k] * slack[k]));
            truecomp = std::max(truecomp, std::abs(reaction[k] * By.gap_m[k]));
            overlap = std::max(overlap, -By.gap_m[k]);
            active += reaction[k] > p->dual_negative_N;
            active_walls += pj[k] < 0 && reaction[k] > p->dual_negative_N;
        }
        comp /= scale;
        truecomp /= scale;
        const double correction = max_bubble_norm(s, radius);  // pretraining tier: actual displacement
        gates_out[0] = local_m <= p->mobility_residual_m && local_N <= force_tol && primal <= p->primal_violation_m &&
                       dual <= dual_tol && comp <= p->complementarity_equivalent_gap_m;
        gates_out[1] = overlap <= std::min(p->hard_geometry_m, p->contact_overlap_m);
        gates_out[2] = truecomp <= p->actual_geometry_complementarity_m;
        gates_out[3] = true_m <= p->mobility_residual_m && true_N <= force_tol;
        gates_out[4] = correction <= p->contact_correction_m;
        counts_out[1] = active;
        counts_out[3] = active_walls;
        const bool all_pass = gates_out[0] && gates_out[1] && gates_out[2] && gates_out[3] && gates_out[4];
        if (all_pass || !gates_out[0]) break;
        q = y;
    }
    counts_out[2] = std::min(iteration + 1, p->max_sequential_qp);

    // CANDIDATE_COVERAGE: every pair within R_i + R_j at the new positions must be a candidate
    bool any_near = false, covered = true;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double dx = y[3 * j] - y[3 * i], dy = y[3 * j + 1] - y[3 * i + 1], dz = y[3 * j + 2] - y[3 * i + 2];
            const double radius_sum = radii[i] + radii[j];
            if (dx * dx + dy * dy + dz * dz <= radius_sum * radius_sum) {
                any_near = true;
                covered = covered && candidate[static_cast<size_t>(i) * n + j];
            }
        }
        for (int w = 0; w < walls.count; ++w) {  // and every bubble touching a wall
            if (walls.gap(w, y.data() + 3 * i, radii[i]) <= 0.0) {
                any_near = true;
                covered = covered && wall_candidate[static_cast<size_t>(i) * walls.count + w];
            }
        }
    }
    if (any_near) gates_out[5] = covered;

    for (int a = 0; a < dim; ++a) positions_out[a] = y[a];
    return status;
}

// The QP of contact_step() at its first linearization (q = x), handed out so that it can be solved elsewhere
// (2026-11-14, stage 3 of docs/STAGE3 - GLOBAL.md: steps of a run tried with other QP solvers outside the run).
// Inputs as contact_step(). Always writes *nnz_out (non-zeros of A, both triangles) and *m_out (candidate rows);
// when they fit capacity_nnz and capacity_m, also A in CSC form (a_ptr: 3n + 1, a_rows, a_values), b (3n), the
// rows (pi, pj; j = -1 - w for wall w), their unit normals (m x 3, row major) and offset (m, gaps over R). The QP is
// min 1/2 s'As - b's, B s + offset >= 0, B row k: -n_k on bubble pi[k], +n_k on bubble pj[k] (none for a wall).
// Returns STATUS_FACTOR_FAILED when A has no Cholesky factor, else 0.
int contact_qp_export(int n, const double* x, const double* force, const double* radii, const double* drag_radii,
                      double radius, double zeta, double dt, int n_walls, const double* wall_normals, const double* wall_offsets,
                      int capacity_nnz, int capacity_m, int* nnz_out, int* m_out, int* a_ptr, int* a_rows,
                      double* a_values, double* b_out, int* pi_out, int* pj_out, double* normals_out,
                      double* offset_out) {
    const int dim = 3 * n;
    const Walls walls{n_walls, wall_normals, wall_offsets};
    const SparseMatrix A = resistance(n, x, radii, drag_radii, radius, walls);
    const Factor factor(A);
    if (factor.info() != Eigen::Success) return STATUS_FACTOR_FAILED;
    VectorXd b(dim);
    for (int a = 0; a < dim; ++a) b[a] = dt * force[a] / (zeta * radius);
    const double reach = max_bubble_norm(factor.solve(b), radius);
    std::vector<int> pi, pj;
    std::vector<bool> candidate, wall_candidate;
    find_candidates(n, x, radii, radius, walls, reach, pi, pj, candidate, wall_candidate);
    const Constraints B = candidate_geometry(x, pi, pj, radii, walls);
    *nnz_out = static_cast<int>(A.nonZeros());
    *m_out = B.size();
    if (*nnz_out > capacity_nnz || *m_out > capacity_m) return 0;
    std::copy(A.outerIndexPtr(), A.outerIndexPtr() + dim + 1, a_ptr);
    std::copy(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros(), a_rows);
    std::copy(A.valuePtr(), A.valuePtr() + A.nonZeros(), a_values);
    std::copy(b.data(), b.data() + dim, b_out);
    for (int k = 0; k < B.size(); ++k) {
        pi_out[k] = B.i[k];
        pj_out[k] = B.j[k];
        normals_out[3 * k] = B.nx[k];
        normals_out[3 * k + 1] = B.ny[k];
        normals_out[3 * k + 2] = B.nz[k];
        offset_out[k] = B.gap_m[k] / radius;
    }
    return 0;
}
}
