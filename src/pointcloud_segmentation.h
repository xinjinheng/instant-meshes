/*
    pointcloud_segmentation.h: 3D point cloud semantic segmentation and mesh generation linkage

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

/**
 * @brief 3D point cloud semantic segmentation and mesh generation linkage module
 * 
 * This module performs semantic annotation of input point clouds (distinguishing different object parts)
 * and automatically adopts differentiated mesh generation strategies based on different semantic regions.
 */
class PointCloudSegmentation {
public:
    /**
     * @brief Semantic class structure
     */
    struct SemanticClass {
        std::string name;                  // Class name (e.g., "body", "head", "arm")
        uint32_t id;                      // Class ID
        Float vertex_density;             // Vertex density for mesh generation
        Float smoothness;                 // Smoothness parameter
        Float feature_importance;         // Feature importance weight
        bool enable_detail_preservation;  // Whether to preserve details

        SemanticClass() : id(0), vertex_density(1.0f), smoothness(0.5f), feature_importance(1.0f), enable_detail_preservation(true) {}
        SemanticClass(const std::string &n, uint32_t i) : name(n), id(i), vertex_density(1.0f), smoothness(0.5f), feature_importance(1.0f), enable_detail_preservation(true) {}
    };

    /**
     * @brief Segmented point cloud structure
     */
    struct SegmentedPointCloud {
        MatrixXf V;                       // Point positions
        MatrixXf N;                       // Point normals
        VectorXu labels;                  // Semantic labels for each point
        std::map<uint32_t, SemanticClass> classes;  // Semantic classes
        std::vector<std::string> class_names;        // Class names in order
    };

    /**
     * @brief Mesh generation parameters per semantic region
     */
    struct RegionMeshParams {
        uint32_t semantic_class;         // Semantic class ID
        uint32_t vertex_density;         // Vertex density (vertices per unit area)
        uint32_t smooth_iterations;      // Number of smoothing iterations
        Float crease_angle;              // Crease angle threshold
        int rosy;                        // Rotation symmetry type
        int posy;                        // Position symmetry type

        RegionMeshParams() : semantic_class(0), vertex_density(100), smooth_iterations(2), crease_angle(-1.0f), rosy(4), posy(4) {}
    };

    /**
     * @brief Constructor
     */
    PointCloudSegmentation();

    /**
     * @brief Destructor
     */
    ~PointCloudSegmentation();

    /**
     * @brief Load a point cloud from file
     * 
     * @param filename Point cloud filename
     * @param V Point positions (output)
     * @param N Point normals (output)
     * @return true if loading was successful
     */
    bool loadPointCloud(const std::string &filename, MatrixXf &V, MatrixXf &N);

    /**
     * @brief Perform semantic segmentation on a point cloud
     * 
     * @param V Point positions
     * @param N Point normals
     * @param[out] segmented_pc Segmented point cloud with semantic labels
     * @return true if segmentation was successful
     */
    bool segmentPointCloud(const MatrixXf &V, const MatrixXf &N, SegmentedPointCloud &segmented_pc);

    /**
     * @brief Generate mesh from segmented point cloud with region-specific parameters
     * 
     * @param segmented_pc Segmented point cloud
     * @param[out] mRes Multi-resolution hierarchy containing the generated mesh
     * @param region_params Region-specific mesh generation parameters
     * @return true if mesh generation was successful
     */
    bool generateMeshFromSegmentedPC(const SegmentedPointCloud &segmented_pc, MultiResolutionHierarchy &mRes, const std::vector<RegionMeshParams> &region_params);

    /**
     * @brief Automatically determine mesh generation parameters based on semantic regions
     * 
     * @param segmented_pc Segmented point cloud
     * @param[out] region_params Region-specific mesh generation parameters
     * @return true if parameter determination was successful
     */
    bool autoDetermineRegionParams(const SegmentedPointCloud &segmented_pc, std::vector<RegionMeshParams> &region_params);

    /**
     * @brief Add a semantic class
     * 
     * @param cls Semantic class to add
     */
    void addSemanticClass(const SemanticClass &cls);

    /**
     * @brief Get all semantic classes
     * 
     * @return Map of semantic classes
     */
    const std::map<uint32_t, SemanticClass> &getSemanticClasses() const;

    /**
     * @brief Set the semantic class for a specific region
     * 
     * @param region_id Region ID
     * @param class_id Semantic class ID
     */
    void setRegionSemanticClass(uint32_t region_id, uint32_t class_id);

    /**
     * @brief Get the semantic class for a specific region
     * 
     * @param region_id Region ID
     * @return Semantic class ID
     */
    uint32_t getRegionSemanticClass(uint32_t region_id) const;

    /**
     * @brief Save segmented point cloud to file
     * 
     * @param filename Output filename
     * @param segmented_pc Segmented point cloud
     * @return true if saving was successful
     */
    bool saveSegmentedPointCloud(const std::string &filename, const SegmentedPointCloud &segmented_pc);

    /**
     * @brief Load segmented point cloud from file
     * 
     * @param filename Input filename
     * @param[out] segmented_pc Segmented point cloud
     * @return true if loading was successful
     */
    bool loadSegmentedPointCloud(const std::string &filename, SegmentedPointCloud &segmented_pc);

private:
    class Impl;
    Impl *m_impl;
};
