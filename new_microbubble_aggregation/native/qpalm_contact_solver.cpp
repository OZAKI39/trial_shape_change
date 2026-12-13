// QPALM back end of the pretraining-tier contact QP; see native/qpalm_contact_solver.h.
// Compiled into the contact library together with native/contact_step.cpp (CONTACT_WITH_QPALM), against the QPALM
// installation of QPALM_DIR (QPALM 1.3.0 with LADEL, built with CMake: libqpalm_cxx.a, libqpalm.a, libladel.a,
// libladel_amd.a), C++17.

#include "qpalm_contact_solver.h"

#include <chrono>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Same column pointers and row indices (values may differ); both compressed
bool same_pattern(const qpalm::sparse_mat_t& a, const qpalm::sparse_mat_t& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.nonZeros() != b.nonZeros()) return false;
    for (Eigen::Index c = 0; c <= a.cols(); ++c)
        if (a.outerIndexPtr()[c] != b.outerIndexPtr()[c]) return false;
    for (Eigen::Index k = 0; k < a.nonZeros(); ++k)
        if (a.innerIndexPtr()[k] != b.innerIndexPtr()[k]) return false;
    return true;
}

}  // namespace

QpalmContactSolver::QpalmContactSolver(const QpalmContactSettings& settings) {
    settings_.verbose = 0;
    settings_.eps_abs = settings.eps_abs;
    settings_.eps_rel = settings.eps_rel;
    settings_.max_iter = settings.max_iter;
}

int QpalmContactSolver::solve(const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b,
                              const std::vector<int>& pi, const std::vector<int>& pj,
                              const std::vector<double>& nx, const std::vector<double>& ny,
                              const std::vector<double>& nz, const Eigen::VectorXd& offset, Eigen::VectorXd& s,
                              Eigen::VectorXd& lam, QpalmContactInfo& info) {
    const auto start = Clock::now();
    const Eigen::Index dim = b.size();
    const Eigen::Index m = static_cast<Eigen::Index>(pi.size());

    // Q: the upper triangle of A, with QPALM's sparse index type (64-bit in this LADEL build)
    std::vector<qpalm::triplet_t> t;
    t.reserve(A.nonZeros());
    for (int c = 0; c < A.outerSize(); ++c)
        for (Eigen::SparseMatrix<double>::InnerIterator it(A, c); it; ++it)
            if (it.row() <= it.col()) t.emplace_back(it.row(), it.col(), it.value());
    qpalm::sparse_mat_t Q(dim, dim);
    Q.setFromTriplets(t.begin(), t.end());
    Q.makeCompressed();

    // B: row k is -n_k on the three coordinates of bubble i and +n_k on those of bubble j
    t.clear();
    t.reserve(6 * pi.size());
    for (Eigen::Index k = 0; k < m; ++k) {
        const double normal[3] = {nx[k], ny[k], nz[k]};
        for (int axis = 0; axis < 3; ++axis) {
            t.emplace_back(k, 3 * pi[k] + axis, -normal[axis]);
            if (pj[k] >= 0) t.emplace_back(k, 3 * pj[k] + axis, normal[axis]);  // wall rows: bubble i only
        }
    }
    qpalm::sparse_mat_t C(m, dim);
    C.setFromTriplets(t.begin(), t.end());
    C.makeCompressed();
    const qpalm::vec_t q = -b;
    const qpalm::vec_t lower = -offset;
    const qpalm::vec_t upper = qpalm::vec_t::Constant(m, QPALM_INFTY);
    info.build_s = seconds_since(start);

    // Warm start: the last displacement, and the last y of the pairs that are still candidates (both pair lists are
    // sorted by (i, j), so one merge matches them)
    const bool warm = solver_ != nullptr && x_.size() == dim;
    qpalm::vec_t y0 = qpalm::vec_t::Zero(m);
    if (warm) {
        size_t a = 0;
        for (Eigen::Index k = 0; k < m; ++k) {
            while (a < pi_.size() && (pi_[a] < pi[k] || (pi_[a] == pi[k] && pj_[a] < pj[k]))) ++a;
            if (a < pi_.size() && pi_[a] == pi[k] && pj_[a] == pj[k]) y0[k] = y_[a];
        }
    }

    // Same pairs give the same pattern of B; Q's pattern follows the lubricated pairs.
    const bool keep = solver_ != nullptr && pi == pi_ && pj == pj_ && same_pattern(Q, Q_);
    if (keep) {
        const auto t0 = Clock::now();
        solver_->update_Q_A(Eigen::Map<const qpalm::vec_t>(Q.valuePtr(), Q.nonZeros()),
                            Eigen::Map<const qpalm::vec_t>(C.valuePtr(), C.nonZeros()));
        solver_->update_q(q);
        solver_->update_bounds(lower, upper);
        info.update_s = seconds_since(t0);
        info.rebuilt = 0;
    } else {
        const auto t0 = Clock::now();
        qpalm::Data data(dim, m);
        data.set_Q(Q);
        data.set_A(C);
        data.q = q;
        data.bmin = lower;
        data.bmax = upper;
        solver_ = std::make_unique<qpalm::Solver>(data, settings_);
        info.setup_s = seconds_since(t0);
        info.rebuilt = 1;
        Q_ = Q;
    }
    pi_ = pi;
    pj_ = pj;

    const auto t1 = Clock::now();
    if (warm) solver_->warm_start(x_, y0);
    solver_->solve();
    info.solve_s = seconds_since(t1);
    const qpalm::Info& result = solver_->get_info();
    info.iterations = static_cast<int>(result.iter);
    info.status = static_cast<int>(result.status_val);

    const qpalm::SolutionView solution = solver_->get_solution();
    x_ = solution.x;
    y_ = solution.y;
    s = x_;
    lam = -y_;
    return info.status;
}

extern "C" {

// One solver per run (contact.CompiledContactStep); settings from the policy "qpalm"
void* qpalm_contact_new(double eps_abs, double eps_rel, int max_iter) {
    return new QpalmContactSolver(QpalmContactSettings{eps_abs, eps_rel, max_iter});
}

void qpalm_contact_free(void* solver) { delete static_cast<QpalmContactSolver*>(solver); }

}  // extern "C"
