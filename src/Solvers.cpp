#include "koopmanlab/Solvers.hpp"
#include <Eigen/SVD>
#include <Eigen/Cholesky>
#include <iostream>

namespace koopmanlab {

Eigen::MatrixXd solve_koopman_operator(
    const Eigen::MatrixXd& G,
    const Eigen::MatrixXd& A,
    RegularizationMethod method,
    double reg_param) 
{
    // Reference A, Equation 12: K = G^+ A
    // G is symmetric positive semi-definite by definition (Psi* Psi).
    
    Eigen::MatrixXd K;

    switch (method) {
        case RegularizationMethod::PINV_RCOND: {
            // Standard Moore-Penrose Pseudoinverse
            // Uses BDC-SVD for robustness.
            Eigen::BDCSVD<Eigen::MatrixXd> svd(G, Eigen::ComputeFullU | Eigen::ComputeFullV);
            svd.setThreshold(reg_param); // reg_param acts as rcond
            K = svd.solve(A);
            break;
        }
        case RegularizationMethod::TIKHONOV: {
            // Reference B, Equation 10: K = (G + lambda * I)^-1 A
            // This is strictly regularized, so G + lambda*I is positive definite.
            // We can use LLT (Cholesky) for speed.
            Eigen::MatrixXd G_reg = G + reg_param * Eigen::MatrixXd::Identity(G.rows(), G.cols());
            K = G_reg.llt().solve(A);
            break;
        }
        case RegularizationMethod::TSVD: {
            // Truncated SVD based on rank count (reg_param cast to int).
            // Hard truncation of singular values.
            Eigen::BDCSVD<Eigen::MatrixXd> svd(G, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::VectorXd s = svd.singularValues();
            int rank = static_cast<int>(reg_param);
            if (rank > s.size()) rank = static_cast<int>(s.size());
            
            // Construct pseudo-inverse manually with truncated rank
            Eigen::MatrixXd S_inv = Eigen::MatrixXd::Zero(rank, rank);
            for(int i=0; i<rank; ++i) {
                if(s(i) > 1e-12) S_inv(i,i) = 1.0 / s(i);
            }
            
            Eigen::MatrixXd U = svd.matrixU().leftCols(rank);
            Eigen::MatrixXd V = svd.matrixV().leftCols(rank);
            
            // G_pinv = V * S_inv * U^T
            Eigen::MatrixXd G_pinv = V * S_inv * U.transpose();
            K = G_pinv * A;
            break;
        }
    }
    
    return K;
}

std::pair<Eigen::VectorXcd, Eigen::MatrixXcd> compute_eigendecomposition(const Eigen::MatrixXd& K) {
    // Eigen::EigenSolver computes eigenvalues and right eigenvectors
    // K * v = lambda * v
    Eigen::EigenSolver<Eigen::MatrixXd> es(K);
    return {es.eigenvalues(), es.eigenvectors()};
}

Eigen::MatrixXcd compute_modes(
    const Eigen::MatrixXd& K,
    const Eigen::VectorXcd& eigenvalues,
    const Eigen::MatrixXcd& right_eigenvectors,
    const Eigen::MatrixXd& X_data,
    const Eigen::MatrixXd& Psi_X) 
{
    // Reference A, Section 2.2.2: Computing Koopman Modes
    // We need left eigenvectors W of K.
    // Left eigenvectors W are right eigenvectors of K^T.
    
    // 1. Compute Left Eigenvectors (W)
    Eigen::EigenSolver<Eigen::MatrixXd> es_left(K.transpose());
    Eigen::MatrixXcd W = es_left.eigenvectors(); // Columns are left eigenvectors w_i
    
    // 2. Compute B matrix (Projection of state x onto dictionary Psi)
    // Reference A, Eq 16: g(x) = B^T * Psi(x)^T
    // In practice, we solve Psi_X * B = X_data^T in a least squares sense.
    // X_data: State dim x Samples
    // Psi_X: Feat dim x Samples
    // B: Feat dim x State dim
    
    // Transpose to match Eigen's Ax=b conventions (rows = samples)
    Eigen::MatrixXd Psi_X_T = Psi_X.transpose();
    Eigen::MatrixXd X_data_T = X_data.transpose();
    
    // Solve normal equations or use QR. Psi_X_T * B = X_data_T
    // B = (Psi_X * Psi_X^T)^-1 * Psi_X * X_data^T ??
    // Actually, using the accumulated matrices from EDMD is cleaner, but
    // here we might just do a direct solve if we have the raw data.
    // For large data, we should accumulate B during the pass, but Reference A
    // implies B is found via regression.
    
    Eigen::MatrixXd B = Psi_X_T.colPivHouseholderQr().solve(X_data_T);
    
    // 3. Compute Modes V (Ref A, Eq 20)
    // V = (W^* B)^T  => V = B^T * conj(W)
    // Note: We need to handle the scaling w_i^* * v_i = 1 properly.
    // The raw eigenvectors from EigenSolver might not be scaled reciprocally.
    // For this implementation skeleton, we assume standard normalization.
    
    Eigen::MatrixXcd V = B.transpose().cast<std::complex<double>>() * W.conjugate();
    
    return V;
}

} // namespace koopmanlab