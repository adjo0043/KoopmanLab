#include <koopmanlab/API.hpp>
#include <iostream>
#include <vector>

// Simple manual data source for demonstration
class InMemorySource : public koopmanlab::ISnapshotPairSource {
    koopmanlab::SnapshotBatch data;
    bool consumed = false;
public:
    InMemorySource(const Eigen::MatrixXd& X, const Eigen::MatrixXd& Y) {
        data.X = X;
        data.Y = Y;
    }
    std::optional<koopmanlab::SnapshotBatch> next_batch() override {
        if (consumed) return std::nullopt;
        consumed = true;
        return data;
    }
    void reset() override { consumed = false; }
    long state_dimension() const override { return data.X.rows(); }
};

// Monomial dictionary: [1, x, y, x^2, y^2, xy] for 2D state
class QuadraticDictionary : public koopmanlab::IDictionary {
public:
    long feature_dimension() const override { return 6; }
    
    Eigen::VectorXd map(const Eigen::VectorXd& x) const override {
        Eigen::VectorXd f(6);
        f(0) = 1.0;
        f(1) = x(0);
        f(2) = x(1);
        f(3) = x(0)*x(0);
        f(4) = x(1)*x(1);
        f(5) = x(0)*x(1);
        return f;
    }
    
    Eigen::MatrixXd map_batch(const Eigen::MatrixXd& X) const override {
        long cols = X.cols();
        Eigen::MatrixXd F(6, cols);
        for(long i=0; i<cols; ++i) {
            F.col(i) = map(X.col(i));
        }
        return F;
    }
};

int main() {
    // 1. Generate Synthetic Data: Linear rotation
    // x_{k+1} = [cos t, -sin t; sin t, cos t] * x_k
    double theta = 0.1;
    Eigen::Matrix2d A;
    A << cos(theta), -sin(theta), sin(theta), cos(theta);
    
    int n_samples = 100;
    Eigen::MatrixXd X(2, n_samples);
    X.setRandom();
    Eigen::MatrixXd Y = A * X;

    InMemorySource source(X, Y);
    auto dict = std::make_shared<QuadraticDictionary>();

    // 2. Configure & Fit
    koopmanlab::EDMDOptions opts;
    opts.reg_method = koopmanlab::RegularizationMethod::TIKHONOV;
    opts.reg_param = 1e-6;

    std::cout << "Fitting EDMD..." << std::endl;
    auto model = koopmanlab::fit_edmd(source, dict, opts);

    // 3. Validation
    // The eigenvalues of K should approximate e^(+/- i*theta)
    std::cout << "Eigenvalues:\n" << model.eigenvalues << std::endl;

    // 4. Prediction
    Eigen::VectorXd x0 = X.col(0);
    Eigen::VectorXd pred = model.predict_state(x0);
    Eigen::VectorXd truth = Y.col(0);
    
    std::cout << "State Reconstruction Error: " << (pred - truth).norm() << std::endl;

    return 0;
}