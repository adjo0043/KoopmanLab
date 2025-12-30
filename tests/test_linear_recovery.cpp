#include <catch2/catch_test_macros.hpp>
#include <koopmanlab/API.hpp>

// Basic in-memory source adapter for tests
class TestSource : public koopmanlab::ISnapshotPairSource {
    koopmanlab::SnapshotBatch b;
    bool done = false;
public:
    TestSource(const Eigen::MatrixXd& X, const Eigen::MatrixXd& Y) {
        b.X = X; b.Y = Y;
    }
    std::optional<koopmanlab::SnapshotBatch> next_batch() override {
        if (done) return std::nullopt;
        done = true;
        return b;
    }
    void reset() override { done = false; }
    long state_dimension() const override { return b.X.rows(); }
};

// Dictionary: Identity map (sufficient for linear systems)
class IdentityDict : public koopmanlab::IDictionary {
    long dim;
public:
    IdentityDict(long d) : dim(d) {}
    long feature_dimension() const override { return dim; }
    Eigen::VectorXd map(const Eigen::VectorXd& x) const override { return x; }
    Eigen::MatrixXd map_batch(const Eigen::MatrixXd& X) const override { return X; }
};

TEST_CASE("EDMD Recovers Linear System", "[core]") {
    // System: x_{k+1} = A x_k
    // A = [0.5, 0; 0, 2.0]
    Eigen::Matrix2d A_true;
    A_true << 0.5, 0.0, 0.0, 2.0;

    int n_samples = 50;
    Eigen::MatrixXd X(2, n_samples);
    X.setRandom();
    Eigen::MatrixXd Y = A_true * X;

    TestSource source(X, Y);
    auto dict = std::make_shared<IdentityDict>(2);

    koopmanlab::EDMDOptions opts;
    // For exact linear systems with sufficient data, K should be exactly A
    opts.reg_method = koopmanlab::RegularizationMethod::PINV_RCOND;
    opts.reg_param = 1e-8;

    auto model = koopmanlab::fit_edmd(source, dict, opts);

    // K matrix should transpose to A (since K acts on observables)
    // Ref A, Eq 1: K psi = psi o F. For linear psi(x)=x, K*x = A*x.
    // In standard EDMD matrix notation K approximates A^T if vectors are columns?
    // Let's check eigenvalues. They must match.
    
    Eigen::VectorXcd evals = model.eigenvalues;
    
    // Sort for comparison
    std::vector<double> ev_real;
    for(auto c : evals) ev_real.push_back(c.real());
    std::sort(ev_real.begin(), ev_real.end());

    REQUIRE(ev_real.size() == 2);
    REQUIRE(std::abs(ev_real[0] - 0.5) < 1e-4);
    REQUIRE(std::abs(ev_real[1] - 2.0) < 1e-4);
}