// ProxQP back end of the pretraining-tier contact QP (stage 2 of docs/STAGE2-CONTACT.pdf, 2026-11-12, user
// request: evaluate ProxSuite's sparse ProxQP against OSQP). Built only into the ProxQP variant of the contact
// library (CONTACT_WITH_PROXQP, microbubble.contact.cached_contact_library with a ProxSuite installation); the
// DAQP and OSQP paths of native/contact_step.cpp are unchanged.
//
// The same QP as the OSQP back end (s: displacements in units of the reference radius R),
//     min 1/2 s'As - b's   s.t.   B s + offset >= 0,
// handed to ProxQP 0.8 (proximal augmented-Lagrangian QP solver, header-only C++, BSD-2) in sparse form:
//     H = A (ProxQP reads its upper triangle), g = -b, no equality constraints,
//     C = B (row k: -n_k on bubble i, +n_k on bubble j; a wall row, j < 0, only -n_k on bubble i), l = -offset, u = +infinity (ProxQP's infinite bound).
// ProxQP's inequality multiplier z is <= 0 on an active lower bound (H x + g + C'z = 0), so the contact
// multipliers of the step are lam = -z, as with OSQP's y.
//
// One solver per run (contact.CompiledContactStep keeps it through proxqp_contact_new/_free), managed as the
// OSQP back end: the same candidate pairs and the same sparsity of A as at the last set-up: the values are
// updated in place (QP::update) and ProxQP starts from its last solution; otherwise a new QP is set up (init)
// and warm-started with the last displacement and the last multipliers of the pairs that are still candidates
// (matched by bubble indices; new pairs start at 0).

#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <proxsuite/proxqp/sparse/sparse.hpp>

#include <memory>
#include <vector>

// Policy "proxqp" (ctypes arguments of proxqp_contact_new in contact.py)
struct ProxqpContactSettings {
    double eps_abs;
    double eps_rel;
    int max_iter;
};

// What one solve did, for the step records (seconds, wall clock)
struct ProxqpContactInfo {
    double build_s = 0.0;   // H, C, g, l, u
    double setup_s = 0.0;   // init (and warm start) when the QP was set up again
    double update_s = 0.0;  // update when it was kept
    double solve_s = 0.0;   // solve
    int rebuilt = 0;        // 1: set up again, 0: updated in place
    int iterations = 0;     // ProxQP's iterations
    int status = 0;         // 1: PROXQP_SOLVED, 0 otherwise
};

class ProxqpContactSolver {
public:
    explicit ProxqpContactSolver(const ProxqpContactSettings& settings) : settings_(settings) {}

    // Solves the QP for the candidate pairs (pi[k], pj[k]) with unit normals (nx, ny, nz)[k]; A: resistance matrix
    // (3n x 3n, symmetric), b: free-displacement right-hand side, offset: linearized gaps over R. Writes s (3n) and
    // lam (m) and returns 1 when ProxQP reports PROXQP_SOLVED, 0 otherwise.
    int solve(const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b, const std::vector<int>& pi,
              const std::vector<int>& pj, const std::vector<double>& nx, const std::vector<double>& ny,
              const std::vector<double>& nz, const Eigen::VectorXd& offset, Eigen::VectorXd& s,
              Eigen::VectorXd& lam, ProxqpContactInfo& info);

private:
    using QP = proxsuite::proxqp::sparse::QP<double, int>;

    ProxqpContactSettings settings_;
    std::unique_ptr<QP> qp_;
    Eigen::SparseMatrix<double> A_;  // A of the last set-up: its sparsity decides update or set-up
    std::vector<int> pi_, pj_;       // pairs of the last solve (sorted by (i, j), as the candidates)
    Eigen::VectorXd x_, z_;          // last solution in ProxQP's variables (displacement, z = -lam)
};
