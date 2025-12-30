/**
 * @file Solvers.hpp
 * @brief Internal linear algebra solvers for EDMD.
 *
 * Provides implementations for solving the least-squares problem
 * defining the Koopman approximation K.
 */
#pragma once
#include <Eigen/Dense>
#include <optional>
#include "KoopmanModel.hpp"

namespace koopmanlab {

/**
 * @brief Computes the Koopman operator approximation K.
 *
 * Solves the linear system resulting from minimizing the residual sum of squares.
 * Corresponds to Reference A, Equation 12: K = G^+ A.
 *
 * @param G The matrix G = (1/M) * sum(Psi(x_i)^* Psi(x_i)).
 * @param A The matrix A = (1/M) * sum(Psi(x_i)^* Psi(y_i)).
 * @param method The regularization strategy to use.
 * @param reg_param Hyperparameter for regularization (rcond, lambda, or rank).
 * @return The approximated matrix K.
 */
Eigen::MatrixXd solve_koopman_operator(
    const Eigen::MatrixXd& G,
    const Eigen::MatrixXd& A,
    RegularizationMethod method,
    double reg_param);

/**
 * @brief Performs spectral decomposition on the operator K.
 *
 * Computes eigenvalues and right eigenvectors (Reference A, Eq. 14).
 * Also computes the left eigenvectors required for Koopman modes (Reference A, Eq. 20).
 *
 * @param K The approximated Koopman operator.
 * @return A pair of (Eigenvalues, Right Eigenvectors).
 */
std::pair<Eigen::VectorXcd, Eigen::MatrixXcd> compute_eigendecomposition(const Eigen::MatrixXd& K);

/**
 * @brief Computes Koopman modes.
 *
 * Implements Reference A, Equation 20: V = (W^* B)^T.
 * Requires the left eigenvectors W of K.
 *
 * @param K The operator matrix.
 * @param eigenvalues The computed eigenvalues.
 * @param right_eigenvectors The computed right eigenvectors.
 * @param X_data Original state snapshots (to compute B).
 * @param Psi_X Feature matrix of X_data.
 * @return Matrix of modes where columns correspond to eigenvalues.
 */
Eigen::MatrixXcd compute_modes(
    const Eigen::MatrixXd& K,
    const Eigen::VectorXcd& eigenvalues,
    const Eigen::MatrixXcd& right_eigenvectors,
    const Eigen::MatrixXd& X_data,
    const Eigen::MatrixXd& Psi_X);

} // namespace koopmanlab