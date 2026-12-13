// QPALM back end of the pretraining-tier contact QP (stage 3 of docs/STAGE3 - GLOBAL.md, 2026-11-14, user request:
// one sparse solver for the ordinary steps and for the compacted, nearly degenerate contact networks on which
// OSQP's ADMM stalled, WAVYROT_N700 at 3.5247 s). Built only into the QPALM variant of the contact library
// (CONTACT_WITH_QPALM, microbubble.contact.cached_contact_library with a QPALM installation); the DAQP, OSQP and
// ProxQP paths of native/contact_step.cpp are unchanged.
//
// The same QP as the OSQP back end (s: displacements in units of the reference radius R),
//     min 1/2 s'As - b's   s.t.   B s + offset >= 0,
// handed to QPALM 1.3 (proximal augmented Lagrangian with semismooth Newton inner steps on sparse LDL' factors that
// are updated, not refactorized, when the active set changes; C with a C++ interface, LGPL-3.0) in sparse form:
//     Q = upper triangle of A (QPALM keeps only that), q = -b,
//     A_qpalm = B (row k: -n_k on bubble i, +n_k on bubble j; a wall row, j < 0, only -n_k on bubble i),
//     bmin = -offset, bmax = QPALM_INFTY (1e20, QPALM's mark of a one-sided constraint).
// QPALM's multiplier y is <= 0 on an active lower bound (Q s + q + B'y = 0), so the contact multipliers of the step
// are lam = -y, as with OSQP.
//
// One solver per run (contact.CompiledContactStep keeps it through qpalm_contact_new/_free):
//   - the same candidate pairs and the same sparsity of Q as at the last set-up: the values are updated in place
//     (update_Q_A, update_q, update_bounds), which keeps QPALM's symbolic factorization;
//   - otherwise a new solver is set up.
// Either way the solve starts from the last displacement and the last y of the pairs that are still candidates
// (matched by bubble indices; new pairs start at 0): QPALM starts from zero unless given a warm start, so it is
// passed every time.

#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <qpalm.hpp>
#include <qpalm/constants.h>  // QPALM_INFTY, QPALM_SOLVED

#include <memory>
#include <vector>

// Policy "qpalm" (ctypes arguments of qpalm_contact_new in contact.py); the other QPALM settings keep their defaults
struct QpalmContactSettings {
    double eps_abs;
    double eps_rel;
    int max_iter;
};

// What one solve did, for the step records (seconds, wall clock)
struct QpalmContactInfo {
    double build_s = 0.0;   // Q, B, q, bmin, bmax in QPALM's sparse format
    double setup_s = 0.0;   // set-up of a new solver
    double update_s = 0.0;  // update_Q_A, update_q, update_bounds when it was kept
    double solve_s = 0.0;   // warm start and solve
    int rebuilt = 0;        // 1: set up again, 0: updated in place
    int iterations = 0;     // QPALM's iterations (inner Newton iterations, summed over its outer iterations)
    int status = 0;         // QPALM's status_val (QPALM_SOLVED = 1)
};

class QpalmContactSolver {
public:
    explicit QpalmContactSolver(const QpalmContactSettings& settings);

    // Solves the QP for the candidate pairs (pi[k], pj[k]) with unit normals (nx, ny, nz)[k]; A: resistance matrix
    // (3n x 3n, symmetric), b: free-displacement right-hand side, offset: linearized gaps over R. Writes s (3n) and
    // lam (m) and returns QPALM's status_val (QPALM_SOLVED = 1).
    int solve(const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b, const std::vector<int>& pi,
              const std::vector<int>& pj, const std::vector<double>& nx, const std::vector<double>& ny,
              const std::vector<double>& nz, const Eigen::VectorXd& offset, Eigen::VectorXd& s,
              Eigen::VectorXd& lam, QpalmContactInfo& info);

private:
    qpalm::Settings settings_;
    std::unique_ptr<qpalm::Solver> solver_;
    qpalm::sparse_mat_t Q_;          // Q of the last set-up: its sparsity decides update or set-up
    std::vector<int> pi_, pj_;       // pairs of the last solve (sorted by (i, j), as the candidates)
    qpalm::vec_t x_, y_;             // last solution in QPALM's variables (displacement, y = -lam)
};
