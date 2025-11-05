/*
    physical_constraints.h: Physics-based mesh deformation constraint algorithm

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
 * @brief Physics-based mesh deformation constraint algorithm
 * 
 * This module ensures that generated meshes maintain stable topology and
 * meet preset physical properties (volume conservation, uniform stress distribution)
 * when subjected to external forces (stretching, squeezing).
 */
class PhysicalConstraints {
public:
    /**
     * @brief Physical constraint parameters
     */
    struct Parameters {
        Float volume_conservation_weight;  // Weight for volume conservation constraint (0-1)
        Float stress_uniformity_weight;    // Weight for stress uniformity constraint (0-1)
        Float topology_stability_weight;   // Weight for topology stability constraint (0-1)
        Float stiffness;                   // Material stiffness (0-1)
        Float damping;                     // Material damping (0-1)
        Float time_step;                   // Time step for physical simulation
        uint32_t max_iterations;           // Maximum iterations for constraint solving
        Float convergence_threshold;       // Convergence threshold for constraint solving

        Parameters() :
            volume_conservation_weight(0.5f),
            stress_uniformity_weight(0.3f),
            topology_stability_weight(0.2f),
            stiffness(0.8f),
            damping(0.1f),
            time_step(0.01f),
            max_iterations(100),
            convergence_threshold(1e-5f) {}
    };

    /**
     * @brief External force structure
     */
    struct ExternalForce {
        uint32_t vertex_id;                // Vertex ID to apply force to
        Vector3f force;                    // Force vector
        Float magnitude;                   // Force magnitude
        std::string type;                  // Force type (e.g., "stretch", "squeeze", "bend")

        ExternalForce() : vertex_id(0), force(Vector3f::Zero()), magnitude(0.0f), type("") {}
        ExternalForce(uint32_t vid, const Vector3f &f, Float mag, const std::string &t) :
            vertex_id(vid), force(f.normalized()), magnitude(mag), type(t) {}
    };

    /**
     * @brief Constructor
     */
    PhysicalConstraints();

    /**
     * @brief Destructor
     */
    ~PhysicalConstraints();

    /**
     * @brief Set the physical constraint parameters
     * 
     * @param params Parameters to set
     */
    void setParameters(const Parameters &params);

    /**
     * @brief Get the current physical constraint parameters
     * 
     * @return Current parameters
     */
    const Parameters &getParameters() const;

    /**
     * @brief Apply physical constraints to a mesh deformation
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @param forces List of external forces to apply
     * @param delta_time Time delta for the deformation step
     * @return true if deformation was successful
     */
    bool applyConstraints(MultiResolutionHierarchy &mRes, const std::vector<ExternalForce> &forces, Float delta_time = 0.0f);

    /**
     * @brief Compute the volume of the mesh
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Mesh volume
     */
    Float computeMeshVolume(const MultiResolutionHierarchy &mRes) const;

    /**
     * @brief Compute the stress distribution of the mesh
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return Vector of stress values for each vertex
     */
    VectorXf computeStressDistribution(const MultiResolutionHierarchy &mRes) const;

    /**
     * @brief Check if the mesh topology is stable
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return true if topology is stable
     */
    bool checkTopologyStability(const MultiResolutionHierarchy &mRes) const;

    /**
     * @brief Initialize the physical constraints for a mesh
     * 
     * @param mRes Multi-resolution hierarchy containing the mesh data
     * @return true if initialization was successful
     */
    bool initializeConstraints(const MultiResolutionHierarchy &mRes);

    /**
     * @brief Reset the physical constraints
     */
    void resetConstraints();

private:
    class Impl;
    Impl *m_impl;
};
