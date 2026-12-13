// OSQP back end of the pretraining-tier contact QP (stage 1 of docs/STAGE1-CONTACT.pdf, 2026-11-12,
// user request). Built only into the OSQP variant of the contact library (CONTACT_WITH_OSQP,
// microbubble.contact.cached_contact_library with an OSQP installation); the DAQP path of
// native/contact_step.cpp is unchanged.
//
// The QP of native/contact_step.cpp (s: displacements in units of the reference radius R),
//     min 1/2 s'As - b's   s.t.   B s + offset >= 0,
// is handed to OSQP 1.0 (operator-splitting QP solver, C, Apache 2.0) as it is, in sparse form:
//     P = upper triangle of A, q = -b, C = B (row k: -n_k on bubble i, +n_k on bubble j; a wall row, j < 0, only -n_k on bubble i),
//     l = -offset, u = +infinity.
// Neither the dense M = B L^-T nor the working-set table G of DAQP's least-distance form is built.
// OSQP's multiplier y is <= 0 on an active lower bound (P s + q + C'y = 0), so the contact
// multipliers of the step are lam = -y (A s - b = B' lam, lam >= 0).
//
// One solver per run (contact.CompiledContactStep keeps it through osqp_contact_new/_free):
//   - the same candidate pairs and the same sparsity of P as at the last set-up: the matrix values
//     and vectors are updated in place (osqp_update_data_mat, osqp_update_data_vec), and with
//     warm_starting OSQP starts from its last solution;
//   - otherwise the workspace is set up again and warm-started with the last displacement and the
//     last multipliers of the pairs that are still candidates (matched by bubble indices; new pairs
//     start at 0). The bubble count of a run does not change, so the displacement keeps its layout.

#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <osqp/osqp.h>

#include <vector>

// Policy "osqp" (ctypes arguments of osqp_contact_new in contact.py)
struct OsqpContactSettings {
    double eps_abs;
    double eps_rel;
    int max_iter;
    int polishing;
    int warm_starting;
};

// What one solve did, for the step records (seconds, wall clock)
struct OsqpContactInfo {
    double build_s = 0.0;   // P, C, q, l, u in OSQP's sparse format
    double setup_s = 0.0;   // osqp_setup (and warm start) when the workspace was set up again
    double update_s = 0.0;  // osqp_update_data_mat / _vec when it was kept
    double solve_s = 0.0;   // osqp_solve, polishing included
    int rebuilt = 0;        // 1: workspace set up again, 0: updated in place
    int iterations = 0;     // ADMM iterations
    int status = 0;         // OSQP's status_val (1 = OSQP_SOLVED)
    int polish = 0;         // OSQP's status_polish: 1 polished, 0 not performed, -1 failed
};

class OsqpContactSolver {
public:
    explicit OsqpContactSolver(const OsqpContactSettings& settings);
    ~OsqpContactSolver();
    OsqpContactSolver(const OsqpContactSolver&) = delete;
    OsqpContactSolver& operator=(const OsqpContactSolver&) = delete;

    // Solves the QP for the candidate pairs (pi[k], pj[k]) with unit normals (nx, ny, nz)[k];
    // A: resistance matrix (3n x 3n, symmetric), b: free-displacement right-hand side, offset:
    // linearized gaps over R. Writes s (3n) and lam (m) and returns OSQP's status_val, or a
    // negative value when osqp_setup / osqp_update_* failed.
    int solve(const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b, const std::vector<int>& pi,
              const std::vector<int>& pj, const std::vector<double>& nx, const std::vector<double>& ny,
              const std::vector<double>& nz, const Eigen::VectorXd& offset, Eigen::VectorXd& s,
              Eigen::VectorXd& lam, OsqpContactInfo& info);

private:
    using CscMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, OSQPInt>;

    OSQPSettings* settings_ = nullptr;
    OSQPSolver* solver_ = nullptr;
    CscMatrix P_;                 // P of the last set-up: its sparsity decides update or set-up
    std::vector<int> pi_, pj_;    // pairs of the last solve (sorted by (i, j), as the candidates)
    Eigen::VectorXd x_, y_;       // last solution in OSQP's variables (displacement, y = -lam)
};
