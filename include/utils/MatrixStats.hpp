/**
 * @file MatrixStats.hpp
 * @brief Numerical utilities for matrix diagnostics.
 */
#pragma once
#include <Eigen/Dense>
#include <iostream>

namespace koopmanlab::utils {

/**
 * @brief Checks if a matrix contains NaN or Inf.
 */
inline bool is_valid_matrix(const Eigen::MatrixXd& M) {
    return M.allFinite();
}

/**
 * @brief Computes condition number estimate.
 * Used to warn users about rank-deficient G matrices (Reference A, Section 2.2.1).
 */
inline double condition_number(const Eigen::MatrixXd& M) {
    if (M.rows() == 0 || M.cols() == 0) return 0.0;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M);
    double sigma_max = svd.singularValues()(0);
    double sigma_min = svd.singularValues()(svd.singularValues().size() - 1);
    return (sigma_min > 1e-12) ? (sigma_max / sigma_min) : -1.0; // -1 indicates singular/ill-conditioned
}

} // namespace koopmanlab::utils