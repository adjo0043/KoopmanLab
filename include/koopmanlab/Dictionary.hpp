/**
 * @file Dictionary.hpp
 * @brief Interfaces for fixed and trainable dictionaries.
 */
#pragma once
#include <Eigen/Dense>
#include <memory>

namespace koopmanlab {

/**
 * @class IDictionary
 * @brief Interface for a fixed set of observables.
 * Represents \Psi(x) in Reference A, Eq. 8.
 */
class IDictionary {
public:
    virtual ~IDictionary() = default;

    /**
     * @brief Transform state x into feature vector psi(x).
     * @param x Input state vector (dimension N).
     * @return Feature vector (dimension N_k).
     */
    virtual Eigen::VectorXd map(const Eigen::VectorXd& x) const = 0;

    /**
     * @brief Batch transformation.
     * @param X Matrix of states (cols = samples).
     * @return Matrix of features (cols = samples).
     */
    virtual Eigen::MatrixXd map_batch(const Eigen::MatrixXd& X) const = 0;

    /**
     * @brief Returns the size of the dictionary (N_k).
     */
    virtual long feature_dimension() const = 0;
};

/**
 * @class ITrainableDictionary
 * @brief Interface for parameterized dictionaries (e.g., Neural Networks).
 *
 * Implements the architecture described in Reference B, Section III.C,
 * allowing the dictionary \Psi(x; \theta) to be optimized.
 *
 * Must support "fixed" features (constant map, coordinate projections)
 * internally to prevent degenerate solutions (Psi = 0), per Reference B.
 */
class ITrainableDictionary : public IDictionary {
public:
    /**
     * @brief Execute the theta-step of EDMD-DL.
     *
     * Performs gradient descent on the parameters \theta to minimize the residual
     * J(K, \theta) defined in Reference B, Eq. 9.
     *
     * \theta <- \theta - \delta \nabla_\theta J(K, \theta)
     *
     * @param K Current approximation of the Koopman operator.
     * @param X Batch of input states.
     * @param Y Batch of evolved states.
     * @param learning_rate The step size \delta.
     * @param regularization_lambda The regularization parameter \lambda (if needed for gradient).
     * @return The loss value for this batch.
     */
    virtual double train_step(const Eigen::MatrixXd& K, 
                              const Eigen::MatrixXd& X, 
                              const Eigen::MatrixXd& Y,
                              double learning_rate,
                              double regularization_lambda) = 0;

    /**
     * @brief Serialize parameters \theta to a vector (for inspection/saving).
     */
    virtual Eigen::VectorXd get_parameters() const = 0;

    /**
     * @brief Load parameters \theta from a vector.
     */
    virtual void set_parameters(const Eigen::VectorXd& theta) = 0;
};

} // namespace koopmanlab