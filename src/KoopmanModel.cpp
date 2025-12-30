#include "koopmanlab/KoopmanModel.hpp"
#include <stdexcept>

namespace koopmanlab {

Eigen::VectorXd KoopmanModel::predict_observables(const Eigen::VectorXd& x) const {
    if (!dictionary) {
        throw std::runtime_error("KoopmanModel has no dictionary attached.");
    }
    
    // Map state to features: psi(x)
    Eigen::VectorXd psi_x = dictionary->map(x);
    
    // Evolve features one step: K * psi(x)
    // Ref A, Eq 10 (residual ignored for prediction)
    return K.transpose() * psi_x; // Note: In Ref A, K acts on row vectors if Psi is row.
                                  // Implementation usually treats K as acting on column vectors.
                                  // We assume K * psi here. 
                                  // If solvers computed K = G^+ A, K maps column to column.
}

Eigen::VectorXd KoopmanModel::predict_state(const Eigen::VectorXd& x) const {
    // Requires modes to reconstruct state.
    // x_pred = sum( mode_j * lambda_j * eigenfunction_j(x) )
    // This is Reference A, Eq 20.
    
    if (modes.cols() == 0 || eigenvalues.size() == 0) {
        throw std::runtime_error("Spectral decomposition not computed for this model.");
    }
    
    // 1. Evaluate Eigenfunctions
    // phi_j(x) = Psi(x)^T * xi_j (Ref A, Eq 14)
    Eigen::VectorXd psi_x = dictionary->map(x);
    
    // Eigenfunctions at x (vector of scalars)
    Eigen::VectorXcd phi_x = eigenvectors.transpose() * psi_x.cast<std::complex<double>>();
    
    // 2. Sum modes * lambda * phi
    // x_{n+1} approx = sum ( v_j * lambda_j * phi_j(x) )
    Eigen::VectorXcd x_pred_complex = Eigen::VectorXcd::Zero(modes.rows());
    
    for(long j=0; j < eigenvalues.size(); ++j) {
        // Mode j * Lambda j * Phi j (x)
        x_pred_complex += modes.col(j) * eigenvalues(j) * phi_x(j);
    }
    
    // Return real part (assuming dynamics are real)
    return x_pred_complex.real();
}

} // namespace koopmanlab