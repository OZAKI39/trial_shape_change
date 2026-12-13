// ProxQP back end of the pretraining-tier contact QP; see native/proxqp_contact_solver.h.
// Compiled into the contact library together with native/contact_step.cpp (CONTACT_WITH_PROXQP), against the
// header-only ProxSuite installation of PROXSUITE_DIR (include/proxsuite, version 0.8.2 on the server), C++17.

#include "proxqp_contact_solver.h"

#include <chrono>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Same column pointers and row indices (values may differ); both compressed
bool same_pattern(const Eigen::SparseMatrix<double>& a, const Eigen::SparseMatrix<double>& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.nonZeros() != b.nonZeros()) return false;
    for (Eigen::Index c = 0; c <= a.cols(); ++c)
        if (a.outerIndexPtr()[c] != b.outerIndexPtr()[c]) return false;
    for (Eigen::Index k = 0; k < a.nonZeros(); ++k)
        if (a.innerIndexPtr()[k] != b.innerIndexPtr()[k]) return false;
    return true;
}

}  // namespace

int ProxqpContactSolver::solve(const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b,
                               const std::vector<int>& pi, const std::vector<int>& pj,
                               const std::vector<double>& nx, const std::vector<double>& ny,
                               const std::vector<double>& nz, const Eigen::VectorXd& offset, Eigen::VectorXd& s,
                               Eigen::VectorXd& lam, ProxqpContactInfo& info) {
    namespace pq = proxsuite::proxqp;
    const auto start = Clock::now();
    const int dim = static_cast<int>(b.size());
    const int m = static_cast<int>(pi.size());

    // H = A (ProxQP takes its upper triangle); C = B: row k is -n_k on bubble i and +n_k on bubble j
    Eigen::SparseMatrix<double> H = A;
    H.makeCompressed();
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(6 * pi.size());
    for (int k = 0; k < m; ++k) {
        const double normal[3] = {nx[k], ny[k], nz[k]};
        for (int axis = 0; axis < 3; ++axis) {
            t.emplace_back(k, 3 * pi[k] + axis, -normal[axis]);
            if (pj[k] >= 0) t.emplace_back(k, 3 * pj[k] + axis, normal[axis]);  // wall rows: bubble i only
        }
    }
    Eigen::SparseMatrix<double> C(m, dim);
    C.setFromTriplets(t.begin(), t.end());
    C.makeCompressed();
    const Eigen::VectorXd g = -b;
    const Eigen::VectorXd lower = -offset;
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(m, proxsuite::helpers::infinite_bound<double>::value());
    info.build_s = seconds_since(start);

    // Same pairs give the same pattern of C; A's pattern follows the lubricated pairs.
    const bool keep = qp_ != nullptr && pi == pi_ && pj == pj_ && same_pattern(H, A_);
    if (keep) {
        const auto t0 = Clock::now();
        qp_->settings.initial_guess = pq::InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
        qp_->update(H, g, proxsuite::nullopt, proxsuite::nullopt, C, lower, upper);
        info.update_s = seconds_since(t0);
        info.rebuilt = 0;
        const auto t1 = Clock::now();
        qp_->solve();
        info.solve_s = seconds_since(t1);
    } else {
        // Warm start: the last displacement, and the last z of the pairs that are still candidates (both pair
        // lists are sorted by (i, j), so one merge matches them)
        Eigen::VectorXd z0 = Eigen::VectorXd::Zero(m);
        const bool warm = qp_ != nullptr && x_.size() == dim;
        if (warm) {
            size_t a = 0;
            for (int k = 0; k < m; ++k) {
                while (a < pi_.size() && (pi_[a] < pi[k] || (pi_[a] == pi[k] && pj_[a] < pj[k]))) ++a;
                if (a < pi_.size() && pi_[a] == pi[k] && pj_[a] == pj[k]) z0[k] = z_[a];
            }
        }
        const auto t0 = Clock::now();
        qp_ = std::make_unique<QP>(dim, 0, m);
        qp_->settings.eps_abs = settings_.eps_abs;
        qp_->settings.eps_rel = settings_.eps_rel;
        qp_->settings.max_iter = settings_.max_iter;
        qp_->settings.verbose = false;
        qp_->settings.initial_guess =
            warm ? pq::InitialGuessStatus::WARM_START : pq::InitialGuessStatus::NO_INITIAL_GUESS;
        qp_->init(H, g, proxsuite::nullopt, proxsuite::nullopt, C, lower, upper);
        info.setup_s = seconds_since(t0);
        info.rebuilt = 1;
        A_ = H;
        const auto t1 = Clock::now();
        if (warm) {
            const Eigen::VectorXd y0(0);  // no equality constraints
            qp_->solve(x_, y0, z0);
        } else {
            qp_->solve();
        }
        info.solve_s = seconds_since(t1);
    }
    pi_ = pi;
    pj_ = pj;
    x_ = qp_->results.x;
    z_ = qp_->results.z;
    s = x_;
    lam = -z_;
    info.iterations = static_cast<int>(qp_->results.info.iter);
    info.status = qp_->results.info.status == pq::QPSolverOutput::PROXQP_SOLVED ? 1 : 0;
    return info.status;
}

extern "C" {

// One solver per run (contact.CompiledContactStep); settings from the policy "proxqp"
void* proxqp_contact_new(double eps_abs, double eps_rel, int max_iter) {
    return new ProxqpContactSolver(ProxqpContactSettings{eps_abs, eps_rel, max_iter});
}

void proxqp_contact_free(void* solver) { delete static_cast<ProxqpContactSolver*>(solver); }

}  // extern "C"
