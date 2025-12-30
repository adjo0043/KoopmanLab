#include <catch2/catch_test_macros.hpp>
#include <koopmanlab/API.hpp>

// Mock test dictionary
class TestDict : public koopmanlab::IDictionary {
public:
    long feature_dimension() const override { return 2; }
    Eigen::VectorXd map(const Eigen::VectorXd& x) const override {
        return x.head(2);
    }
    Eigen::MatrixXd map_batch(const Eigen::MatrixXd& X) const override {
        return X.topRows(2);
    }
};

TEST_CASE("Dictionary Batch Mapping Consistency", "[dict]") {
    TestDict d;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(4, 10);
    
    Eigen::MatrixXd Y_batch = d.map_batch(X);
    
    for(int i=0; i<10; ++i) {
        Eigen::VectorXd y_single = d.map(X.col(i));
        REQUIRE(y_single.isApprox(Y_batch.col(i)));
    }
}