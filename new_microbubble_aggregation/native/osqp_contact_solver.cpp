// OSQP back end of the pretraining-tier contact QP; see native/osqp_contact_solver.h.
// Compiled into the contact library together with native/contact_step.cpp (CONTACT_WITH_OSQP) and
// linked with OSQP's static library (libosqpstatic.a of OSQP_DIR, built with CMake, double
// precision, 64-bit OSQPInt, built-in QDLDL linear-system solver).

#include "osqp_contact_solver.h"

#include <chrono>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Same column pointers and row indices (values may differ)
template <typename Matrix>
bool same_pattern(const Matrix& a, const Matrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.nonZeros() != b.nonZeros()) return false;
    for (Eigen::Index c = 0; c <= a.cols(); ++c)
        if (a.outerIndexPtr()[c] != b.outerIndexPtr()[c]) return false;
    for (Eigen::Index k = 0; k < a.nonZeros(); ++k)
        if (a.innerIndexPtr()[k] != b.innerIndexPtr()[k]) return false;
    return true;
}

}  // namespace

OsqpContactSolver::OsqpContactSolver(const OsqpContactSettings& settings) {
    settings_ = OSQPSettings_new();
    settings_->verbose = 0;
    settings_->warm_starting = settings.warm_starting;
    settings_->polishing = settings.polishing;
    settings_->eps_abs = settings.eps_abs;
    settings_->eps_rel = settings.eps_rel;
    settings_->max_iter = settings.max_iter;
}

OsqpContactSolver::~OsqpContactSolver() {
    if (solver_ != nullptr) osqp_cleanup(solver_);
    OSQPSettings_free(settings_);
}

int OsqpContactSolver::solve(const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b,
                             const std::vector<int>& pi, const std::vector<int>& pj,
                             const std::vector<double>& nx, const std::vector<double>& ny,
                             const std::vector<double>& nz, const Eigen::VectorXd& offset,
                             Eigen::VectorXd& s, Eigen::VectorXd& lam, OsqpContactInfo& info) {
    const auto start = Clock::now();
    const OSQPInt dim = b.size();
    const OSQPInt m = static_cast<OSQPInt>(pi.size());

    // P: the upper triangle of A (OSQP reads only that), with OSQP's index type
    std::vector<Eigen::Triplet<double, OSQPInt>> t;
    t.reserve(A.nonZeros());
    for (int c = 0; c < A.outerSize(); ++c)
        for (Eigen::SparseMatrix<double>::InnerIterator it(A, c); it; ++it)
            if (it.row() <= it.col()) t.emplace_back(it.row(), it.col(), it.value());
    CscMatrix P(dim, dim);
    P.setFromTriplets(t.begin(), t.end());
    P.makeCompressed();

    // C = B: row k is -n_k on the three coordinates of bubble i and +n_k on those of bubble j
    t.clear();
    t.reserve(6 * pi.size());
    for (OSQPInt k = 0; k < m; ++k) {
        const double normal[3] = {nx[k], ny[k], nz[k]};
        for (int axis = 0; axis < 3; ++axis) {
            t.emplace_back(k, 3 * pi[k] + axis, -normal[axis]);
            if (pj[k] >= 0) t.emplace_back(k, 3 * pj[k] + axis, normal[axis]);  // wall rows: bubble i only
        }
    }
    CscMatrix C(m, dim);
    C.setFromTriplets(t.begin(), t.end());
    C.makeCompressed();

    Eigen::VectorXd q = -b;
    Eigen::VectorXd lower = -offset;
    Eigen::VectorXd upper = Eigen::VectorXd::Constant(m, OSQP_INFTY);
    info.build_s = seconds_since(start);

    // Same pairs give the same pattern of C; P's pattern follows the lubricated pairs.
    const bool keep = solver_ != nullptr && pi == pi_ && pj == pj_ && same_pattern(P, P_);
    if (keep) {
        const auto t0 = Clock::now();
        OSQPInt flag = osqp_update_data_mat(solver_, P.valuePtr(), nullptr, P.nonZeros(), C.valuePtr(), nullptr,
                                            C.nonZeros());
        if (flag == 0) flag = osqp_update_data_vec(solver_, q.data(), lower.data(), upper.data());
        info.update_s = seconds_since(t0);
        info.rebuilt = 0;
        if (flag != 0) return -static_cast<int>(flag) - 100;
    } else {
        const auto t0 = Clock::now();
        // Warm start: the last displacement, and the last y of the pairs that are still candidates
        // (both pair lists are sorted by (i, j), so one merge matches them)
        Eigen::VectorXd y0 = Eigen::VectorXd::Zero(m);
        const bool warm = solver_ != nullptr && x_.size() == dim;
        if (warm) {
            size_t a = 0;
            for (OSQPInt k = 0; k < m; ++k) {
                while (a < pi_.size() && (pi_[a] < pi[k] || (pi_[a] == pi[k] && pj_[a] < pj[k]))) ++a;
                if (a < pi_.size() && pi_[a] == pi[k] && pj_[a] == pj[k]) y0[k] = y_[a];
            }
        }
        if (solver_ != nullptr) osqp_cleanup(solver_);
        solver_ = nullptr;
        // CSC wrappers around Eigen's arrays (not owned): OSQP copies the data in osqp_setup
        OSQPCscMatrix* p_csc = OSQPCscMatrix_new(dim, dim, P.nonZeros(), P.valuePtr(), P.innerIndexPtr(),
                                                 P.outerIndexPtr());
        OSQPCscMatrix* c_csc = OSQPCscMatrix_new(m, dim, C.nonZeros(), C.valuePtr(), C.innerIndexPtr(),
                                                 C.outerIndexPtr());
        OSQPInt flag = osqp_setup(&solver_, p_csc, q.data(), c_csc, lower.data(), upper.data(), m, dim, settings_);
        OSQPCscMatrix_free(p_csc);
        OSQPCscMatrix_free(c_csc);
        if (flag == 0 && warm) flag = osqp_warm_start(solver_, x_.data(), y0.data());
        info.setup_s = seconds_since(t0);
        info.rebuilt = 1;
        P_ = P;
        if (flag != 0) {
            if (solver_ != nullptr) osqp_cleanup(solver_);
            solver_ = nullptr;
            return -static_cast<int>(flag);
        }
    }
    pi_ = pi;
    pj_ = pj;

    const auto t0 = Clock::now();
    osqp_solve(solver_);
    info.solve_s = seconds_since(t0);
    info.iterations = static_cast<int>(solver_->info->iter);
    info.status = static_cast<int>(solver_->info->status_val);
    info.polish = static_cast<int>(solver_->info->status_polish);

    x_ = Eigen::Map<const Eigen::VectorXd>(solver_->solution->x, dim);
    y_ = Eigen::Map<const Eigen::VectorXd>(solver_->solution->y, m);
    s = x_;
    lam = -y_;
    return info.status;
}

extern "C" {

// One solver per run (contact.CompiledContactStep); settings from the policy "osqp"
void* osqp_contact_new(double eps_abs, double eps_rel, int max_iter, int polishing, int warm_starting) {
    return new OsqpContactSolver(OsqpContactSettings{eps_abs, eps_rel, max_iter, polishing, warm_starting});
}

void osqp_contact_free(void* solver) { delete static_cast<OsqpContactSolver*>(solver); }

}  // extern "C"
