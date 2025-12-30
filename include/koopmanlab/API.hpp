/**
 * @file API.hpp
 * @brief High-level entry points for the framework.
 */
#pragma once
#include "KoopmanModel.hpp"
#include "SnapshotPairSource.hpp"
#include "Dictionary.hpp"

namespace koopmanlab {

struct EDMDOptions {
    RegularizationMethod reg_method = RegularizationMethod::PINV_RCOND;
    double reg_param = 1e-5; // rcond for PINV, lambda for Tikhonov, rank for TSVD
    bool compute_modes = true; // Whether to compute B and modes (Ref A Eq 20)
};

struct EDMD_DL_Options {
    EDMDOptions edmd_options;
    int max_epochs = 100;
    int batch_size = 32;
    double learning_rate = 0.001;
    double lambda = 1e-5; // Regularization strength (Ref B, Eq. 9)
    double tolerance = 1e-6; // Stopping criteria (Ref B, Alg 1)
};

/**
 * @brief Fit a standard EDMD model.
 *
 * Implements the algorithm described in Reference A, Section 2.2.
 * 1. Accumulates G and A matrices from source.
 * 2. Solves for K using the specified regularization.
 * 3. Performs spectral decomposition.
 *
 * @param source Data provider.
 * @param dictionary Fixed dictionary of observables.
 * @param options Solver configuration.
 * @return Trained KoopmanModel.
 */
KoopmanModel fit_edmd(
    ISnapshotPairSource& source,
    std::shared_ptr<IDictionary> dictionary,
    const EDMDOptions& options = {}
);

/**
 * @brief Fit an EDMD-DL model.
 *
 * Implements Algorithm 1 from Reference B.
 * Alternates between solving for K (closed form) and optimizing
 * the dictionary parameters \theta (gradient descent).
 *
 * @param source Data provider.
 * @param dictionary Trainable dictionary (must implement gradient steps).
 * @param options Training configuration.
 * @return Trained KoopmanModel.
 */
KoopmanModel fit_edmd_dl(
    ISnapshotPairSource& source,
    std::shared_ptr<ITrainableDictionary> dictionary,
    const EDMD_DL_Options& options
);

} // namespace koopmanlab