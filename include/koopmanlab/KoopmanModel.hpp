/**
 * @file KoopmanModel.hpp
 * @brief Container for the approximated operator and spectral decomposition.
 */
#pragma once
#include <Eigen/Dense>
#include "Dictionary.hpp"

namespace koopmanlab {

/**
 * @class KoopmanModel
 * @brief Represents the finite-dimensional approximation K.
 *
 * Stores K, eigenvalues, eigenvectors, and modes as defined in Reference A.
 */
class KoopmanModel {
public:
    Eigen::MatrixXd K;                 ///< The approximation matrix (Eq. 12, Ref A).
    Eigen::VectorXcd eigenvalues;      ///< Eigenvalues \mu_j.
    Eigen::MatrixXcd eigenvectors;     ///< Right eigenvectors \xi_j.
    Eigen::MatrixXcd modes;            ///< Koopman modes v_j (Eq. 20, Ref A).
    
    // Ownership of the dictionary used to create this model
    std::shared_ptr<const IDictionary> dictionary; 

    /**
     * @brief Predict the evolution of observables.
     * Computes \Psi(x_{n+1}) = K * \Psi(x_n).
     */
    Eigen::VectorXd predict_observables(const Eigen::VectorXd& x) const;

    /**
     * @brief Predict the future state.
     * Requires that the dictionary allows state reconstruction (Matrix B in Ref A).
     * Reconstructs x via Equation 3 in Reference A.
     */
    Eigen::VectorXd predict_state(const Eigen::VectorXd& x) const;
};

/**
 * @enum RegularizationMethod
 * @brief Strategies for solving K = G^+ A.
 */
enum class RegularizationMethod {
    PINV_RCOND, ///< Moore-Penrose Pseudoinverse with reciprocal condition number cut-off.
    TIKHONOV,   ///< Tikhonov regularization (Ref B, Eq. 10).
    TSVD        ///< Truncated SVD (Ref A, text below Eq. 11).
};

} // namespace koopmanlab