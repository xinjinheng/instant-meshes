/*
    reverse_optimization.h: Mesh generation reverse optimization mechanism

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#pragma once

#include "common.h"
#include "hierarchy.h"
#include <vector>
#include <string>
#include <map>
#include <memory>

/**
 * @brief Mesh generation reverse optimization mechanism
 * 
 * This module can back-derive and optimize initial parameters based on user local adjustments,
 * so that subsequent generated meshes automatically fit the user's adjustment style,
 * and support at least 10 levels of parameter backtracking and iterative optimization.
 */
class ReverseOptimization {
public:
    /**
     * @brief Optimization parameter structure
     */
    struct OptimizationParams {
        int rosy;                        // Rotation symmetry type (2, 4, 6)
        int posy;                        // Position symmetry type (3, 4)
        uint32_t smooth_iter;           // Smoothing iterations count
        uint32_t knn_points;            // K-nearest neighbors count
        Float crease_angle;             // Crease angle threshold
        Float scale;                    // Mesh scale factor
        uint32_t face_count;            // Target face count
        uint32_t vertex_count;          // Target vertex count
        bool extrinsic;                 // Extrinsic vs intrinsic mode
        bool align_to_boundaries;       // Align to boundaries flag
        Float stiffness;                // Material stiffness for physical constraints
        Float volume_conservation;      // Volume conservation weight

        OptimizationParams() :
            rosy(4), posy(4), smooth_iter(2), knn_points(10), crease_angle(-1.0f),
            scale(-1.0f), face_count(-1), vertex_count(-1), extrinsic(true),
            align_to_boundaries(false), stiffness(0.8f), volume_conservation(0.5f) {}
    };

    /**
     * @brief User adjustment structure
     */
    struct UserAdjustment {
        uint32_t vertex_id;             // Vertex ID that was adjusted
        Vector3f original_position;     // Original vertex position
        Vector3f adjusted_position;     // Adjusted vertex position
        Float adjustment_strength;      // Adjustment strength (0-1)
        std::string adjustment_type;    // Adjustment type (e.g., "move", "smooth", "constrain")
        uint64_t timestamp;             // Adjustment timestamp

        UserAdjustment() : vertex_id(0), adjustment_strength(1.0f), timestamp(0) {}
        UserAdjustment(uint32_t vid, const Vector3f &orig, const Vector3f &adj, const std::string &type) :
            vertex_id(vid), original_position(orig), adjusted_position(adj), adjustment_strength(1.0f), adjustment_type(type), timestamp(0) {}
    };

    /**
     * @brief Optimization history entry
     */
    struct OptimizationHistory {
        uint32_t level;                 // Optimization level (0-9)
        OptimizationParams params;      // Parameters at this level
        Float error;                    // Optimization error
        std::vector<UserAdjustment> adjustments;  // User adjustments at this level
        uint64_t timestamp;             // Timestamp of this entry

        OptimizationHistory() : level(0), error(0.0f), timestamp(0) {}
    };

    /**
     * @brief Constructor
     */
    ReverseOptimization();

    /**
     * @brief Destructor
     */
    ~ReverseOptimization();

    /**
     * @brief Initialize the reverse optimization mechanism
     * 
     * @param max_levels Maximum number of optimization levels (must be >= 10)
     * @return true if initialization was successful
     */
    bool initialize(uint32_t max_levels = 10);

    /**
     * @brief Record user adjustments to the mesh
     * 
     * @param adjustments List of user adjustments
     * @return true if recording was successful
     */
    bool recordUserAdjustments(const std::vector<UserAdjustment> &adjustments);

    /**
     * @brief Derive optimal parameters from user adjustments
     * 
     * @param mRes Original multi-resolution hierarchy
     * @param[out] optimal_params Derived optimal parameters
     * @return true if parameter derivation was successful
     */
    bool deriveOptimalParameters(const MultiResolutionHierarchy &mRes, OptimizationParams &optimal_params);

    /**
     * @brief Apply reverse optimization to improve mesh generation
     * 
     * @param mRes Multi-resolution hierarchy to optimize
     * @param target_level Target optimization level (0-9)
     * @return true if optimization was successful
     */
    bool applyReverseOptimization(MultiResolutionHierarchy &mRes, uint32_t target_level = 0);

    /**
     * @brief Get the optimization history
     * 
     * @return Vector of optimization history entries
     */
    const std::vector<OptimizationHistory> &getOptimizationHistory() const;

    /**
     * @brief Backtrack to a previous optimization level
     * 
     * @param level Level to backtrack to (0-9)
     * @param[out] params Parameters at the backtracked level
     * @return true if backtracking was successful
     */
    bool backtrackToLevel(uint32_t level, OptimizationParams &params);

    /**
     * @brief Clear the optimization history
     */
    void clearHistory();

    /**
     * @brief Set the maximum number of optimization levels
     * 
     * @param max_levels Maximum number of levels (must be >= 10)
     * @return true if setting was successful
     */
    bool setMaxLevels(uint32_t max_levels);

    /**
     * @brief Get the current maximum number of optimization levels
     * 
     * @return Maximum number of levels
     */
    uint32_t getMaxLevels() const;

    /**
     * @brief Compute the error between the original and adjusted mesh
     * 
     * @param original_mesh Original mesh
     * @param adjusted_mesh Adjusted mesh
     * @return Error value
     */
    Float computeMeshError(const MultiResolutionHierarchy &original_mesh, const MultiResolutionHierarchy &adjusted_mesh) const;

    /**
     * @brief Train the reverse optimization model with user adjustments
     * 
     * @param training_data List of training data entries
     * @return true if training was successful
     */
    bool trainModel(const std::vector<std::pair<MultiResolutionHierarchy, std::vector<UserAdjustment>>> &training_data);

private:
    class Impl;
    Impl *m_impl;
};
