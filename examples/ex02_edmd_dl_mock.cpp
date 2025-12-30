#include <koopmanlab/API.hpp>
#include <iostream>

// Mock data source
class SimpleSource : public koopmanlab::ISnapshotPairSource {
    koopmanlab::SnapshotBatch batch;
    int iter = 0;
public:
    SimpleSource() {
        batch.X = Eigen::MatrixXd::Random(2, 10);
        batch.Y = Eigen::MatrixXd::Random(2, 10);
    }
    std::optional<koopmanlab::SnapshotBatch> next_batch() override {
        if (iter++ > 0) return std::nullopt;
        return batch;
    }
    void reset() override { iter = 0; }
    long state_dimension() const override { return 2; }
};

// Mock Trainable Dictionary
// Simulates a neural network backend without actual NN library
class MockNNDictionary : public koopmanlab::ITrainableDictionary {
    Eigen::VectorXd params; // Simulated weights
public:
    MockNNDictionary() { params = Eigen::VectorXd::Ones(5); }

    long feature_dimension() const override { return 5; }

    Eigen::VectorXd map(const Eigen::VectorXd& x) const override {
        // Dummy mapping: x[0] * weights
        return Eigen::VectorXd::Constant(5, x(0) * params(0));
    }

    Eigen::MatrixXd map_batch(const Eigen::MatrixXd& X) const override {
        return Eigen::MatrixXd::Constant(5, X.cols(), X(0,0) * params(0));
    }

    double train_step(const Eigen::MatrixXd& /*K*/, 
                      const Eigen::MatrixXd& /*X*/, 
                      const Eigen::MatrixXd& /*Y*/,
                      double learning_rate,
                      double /*reg*/) override 
    {
        // Mock gradient descent step
        // In real impl: Compute gradient of residual wrt params
        params.array() -= learning_rate * 0.1;
        std::cout << "[Backend] Gradient step applied. Params[0]: " << params(0) << std::endl;
        return 0.5; // Dummy loss
    }

    Eigen::VectorXd get_parameters() const override { return params; }
    void set_parameters(const Eigen::VectorXd& p) override { params = p; }
};

int main() {
    SimpleSource source;
    auto dict = std::make_shared<MockNNDictionary>();

    koopmanlab::EDMD_DL_Options opts;
    opts.max_epochs = 3;
    opts.learning_rate = 0.01;

    std::cout << "Starting EDMD-DL Loop..." << std::endl;
    auto model = koopmanlab::fit_edmd_dl(source, dict, opts);
    std::cout << "Training complete." << std::endl;

    return 0;
}