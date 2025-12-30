#include "koopmanlab/API.hpp"
#include "koopmanlab/Solvers.hpp"
#include <iostream>

namespace koopmanlab {

// -----------------------------------------------------------------------------
// Classical EDMD Implementation
// -----------------------------------------------------------------------------

KoopmanModel fit_edmd(
    ISnapshotPairSource& source,
    std::shared_ptr<IDictionary> dictionary,
    const EDMDOptions& options) 
{
    long n_features = dictionary->feature_dimension();
    
    // Accumulators for G and A
    // G = Sum Psi(x)*Psi(x)^T
    // A = Sum Psi(x)*Psi(y)^T
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(n_features, n_features);
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n_features, n_features);
    
    // Accumulator for B (Projection of X onto Psi) - needed for modes
    // B_lhs = G
    // B_rhs = Sum Psi(x)*X^T
    long n_states = source.state_dimension();
    Eigen::MatrixXd B_rhs = Eigen::MatrixXd::Zero(n_features, n_states);
    
    long M = 0; // Total samples
    
    source.reset();
    while (auto batch_opt = source.next_batch()) {
        const auto& batch = batch_opt.value();
        long batch_size = batch.X.cols();
        M += batch_size;
        
        // 1. Feature Map
        Eigen::MatrixXd Psi_X = dictionary->map_batch(batch.X);
        Eigen::MatrixXd Psi_Y = dictionary->map_batch(batch.Y);
        
        // 2. Accumulate (Ref A, Eq 13a/b)
        // We accumulate sum and divide by M later
        G += Psi_X * Psi_X.transpose();
        A += Psi_X * Psi_Y.transpose();
        
        if (options.compute_modes) {
            B_rhs += Psi_X * batch.X.transpose();
        }
    }
    
    // Normalize by M (though ratio cancels in G^+ A, good for numerics)
    if (M > 0) {
        G /= static_cast<double>(M);
        A /= static_cast<double>(M);
        B_rhs /= static_cast<double>(M);
    }
    
    // 3. Solve for K
    KoopmanModel model;
    model.dictionary = dictionary;
    model.K = solve_koopman_operator(G, A, options.reg_method, options.reg_param);
    
    // 4. Spectral Analysis
    auto [evals, evecs] = compute_eigendecomposition(model.K);
    model.eigenvalues = evals;
    model.eigenvectors = evecs;
    
    // 5. Compute Modes if requested
    if (options.compute_modes) {
        // Solve G * B = B_rhs for B
        // Ideally reuse factorization of G from solver, but for simplicity re-solve
        // Using Tikhonov for stability in mode projection
        Eigen::MatrixXd B = (G + 1e-6 * Eigen::MatrixXd::Identity(n_features, n_features))
                            .llt().solve(B_rhs);
                            
        // For mode computation we technically need W (left eigenvectors). 
        // We pass dummy X/Psi_X because we pre-calculated B logic here for streaming.
        // We need to refactor compute_modes to accept B directly or adapt here.
        
        // Manual mode computation using pre-computed B to support streaming:
        // Left eigenvectors W are right evecs of K.transpose()
        Eigen::EigenSolver<Eigen::MatrixXd> es_left(model.K.transpose());
        Eigen::MatrixXcd W = es_left.eigenvectors();
        
        // V = B^T * conj(W)
        model.modes = B.transpose().cast<std::complex<double>>() * W.conjugate();
    }
    
    return model;
}

// -----------------------------------------------------------------------------
// EDMD-DL Implementation
// -----------------------------------------------------------------------------

KoopmanModel fit_edmd_dl(
    ISnapshotPairSource& source,
    std::shared_ptr<ITrainableDictionary> dictionary,
    const EDMD_DL_Options& options) 
{
    // Reference B, Algorithm 1
    
    KoopmanModel model;
    model.dictionary = dictionary;
    long n_features = dictionary->feature_dimension();
    
    for (int epoch = 0; epoch < options.max_epochs; ++epoch) {
        // --- Step 1: K-Step (Fix theta, Optimize K) ---
        // Exactly like standard EDMD accumulation
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(n_features, n_features);
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n_features, n_features);
        long M = 0;
        
        source.reset();
        while (auto batch_opt = source.next_batch()) {
            const auto& batch = batch_opt.value();
            M += batch.X.cols();
            
            // Map using current parameters theta
            Eigen::MatrixXd Psi_X = dictionary->map_batch(batch.X);
            Eigen::MatrixXd Psi_Y = dictionary->map_batch(batch.Y);
            
            G += Psi_X * Psi_X.transpose();
            A += Psi_X * Psi_Y.transpose();
        }
        
        if (M > 0) { G /= M; A /= M; }
        
        // Solve K using Tikhonov (Reference B, Eq 10)
        // K = (G + lambda * I)^+ A
        // Note: Reference B implies closed form solve here.
        model.K = solve_koopman_operator(G, A, RegularizationMethod::TIKHONOV, options.lambda);
        
        // --- Step 2: Theta-Step (Fix K, Optimize theta) ---
        double total_loss = 0.0;
        source.reset();
        int batches = 0;
        while (auto batch_opt = source.next_batch()) {
            const auto& batch = batch_opt.value();
            
            // Gradient update delegated to backend
            double loss = dictionary->train_step(
                model.K, 
                batch.X, 
                batch.Y, 
                options.learning_rate, 
                options.lambda
            );
            
            total_loss += loss;
            batches++;
        }
        
        double avg_loss = (batches > 0) ? total_loss / batches : 0.0;
        
        // Logging / Convergence check
        // std::cout << "Epoch " << epoch << " Loss: " << avg_loss << std::endl;
        
        if (avg_loss < options.tolerance) {
            break;
        }
    }
    
    // Final Spectral Decomposition
    auto [evals, evecs] = compute_eigendecomposition(model.K);
    model.eigenvalues = evals;
    model.eigenvectors = evecs;
    
    return model;
}

} // namespace koopmanlab