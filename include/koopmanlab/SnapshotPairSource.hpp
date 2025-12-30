/**
 * @file SnapshotPairSource.hpp
 * @brief Interface for providing data to EDMD solvers.
 */
#pragma once
#include <Eigen/Dense>
#include <optional>
#include <vector>

namespace koopmanlab {

/**
 * @struct SnapshotBatch
 * @brief A container for a batch of snapshot pairs.
 * Corresponds to X and Y matrices in Reference A, Eq. 7.
 */
struct SnapshotBatch {
    Eigen::MatrixXd X; // State snapshots (dim x batch_size)
    Eigen::MatrixXd Y; // Evolved snapshots (dim x batch_size)
};

/**
 * @class ISnapshotPairSource
 * @brief Abstract interface for streaming snapshot data.
 * Allows handling datasets larger than RAM by yielding batches.
 */
class ISnapshotPairSource {
public:
    virtual ~ISnapshotPairSource() = default;

    /**
     * @brief Retrieve the next batch of data.
     * @return A SnapshotBatch, or std::nullopt if data is exhausted.
     */
    virtual std::optional<SnapshotBatch> next_batch() = 0;

    /**
     * @brief Reset the source to the beginning (for multi-pass algorithms).
     */
    virtual void reset() = 0;

    /**
     * @brief Returns the dimension of the state space (N).
     */
    virtual long state_dimension() const = 0;
};

} // namespace koopmanlab