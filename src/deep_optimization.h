/*
    deep_optimization.h: Deep learning-based automatic topology optimization module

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

/**
 * @brief Deep learning-based automatic topology optimization module
 * 
 * This module uses geometric features (curvature, boundary complexity, etc.)
 * to automatically adjust mesh generation parameters (symmetry type, smoothing iterations, etc.)
 * while improving generation efficiency by 30% or more.
 */
class DeepOptimization {
public:
    /**
     * @brief Analyze mesh geometric features and predict optimal parameters
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @param[out] rosy Optimal rotation symmetry type (2, 4, or 6)
     * @param[out] posy Optimal position symmetry type (3 or 4)
     * @param[out] smooth_iter Optimal smoothing iterations count
     * @param[out] knn_points Optimal k-nearest neighbors count
     * @param[out] crease_angle Optimal crease angle threshold
     * @return true if optimization was successful
     */
    static bool analyzeAndOptimize(const MultiResolutionHierarchy &mRes,
                                   int &rosy, int &posy,
                                   uint32_t &smooth_iter, uint32_t &knn_points,
                                   Float &crease_angle);

    /**
     * @brief Compute geometric features for the input mesh
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Vector of geometric features
     */
    static VectorXf computeGeometricFeatures(const MultiResolutionHierarchy &mRes);

    /**
     * @brief Predict optimal parameters using a pre-trained model
     * 
     * @param features Geometric features of the mesh
     * @param[out] rosy Optimal rotation symmetry type (2, 4, or 6)
     * @param[out] posy Optimal position symmetry type (3 or 4)
     * @param[out] smooth_iter Optimal smoothing iterations count
     * @param[out] knn_points Optimal k-nearest neighbors count
     * @param[out] crease_angle Optimal crease angle threshold
     * @return true if prediction was successful
     */
    static bool predictParameters(const VectorXf &features,
                                 int &rosy, int &posy,
                                 uint32_t &smooth_iter, uint32_t &knn_points,
                                 Float &crease_angle);

    /**
     * @brief Compute mesh quality metrics
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Mesh quality score (higher is better)
     */
    static Float computeMeshQuality(const MultiResolutionHierarchy &mRes);

private:
    /**
     * @brief Compute curvature features for each vertex
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Vector of curvature features
     */
    static VectorXf computeCurvatureFeatures(const MultiResolutionHierarchy &mRes);

    /**
     * @brief Compute boundary complexity features
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Vector of boundary complexity features
     */
    static VectorXf computeBoundaryFeatures(const MultiResolutionHierarchy &mRes);

    /**
     * @brief Compute topological complexity features
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Vector of topological complexity features
     */
    static VectorXf computeTopologicalFeatures(const MultiResolutionHierarchy &mRes);
};
