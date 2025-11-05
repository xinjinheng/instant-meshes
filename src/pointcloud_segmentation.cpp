/*
    pointcloud_segmentation.cpp: 3D point cloud semantic segmentation and mesh generation linkage

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "pointcloud_segmentation.h"
#include "hierarchy.h"
#include "meshio.h"
#include <Eigen/Dense>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>

using namespace Eigen;

// Private implementation class
class PointCloudSegmentation::Impl {
public:
    Impl() {}

    ~Impl() {}

    bool loadPointCloud(const std::string &filename, MatrixXf &V, MatrixXf &N) {
        MatrixXu F;
        return load_mesh_or_pointcloud(filename, F, V, N);
    }

    bool segmentPointCloud(const MatrixXf &V, const MatrixXf &N, SegmentedPointCloud &segmented_pc) {
        segmented_pc.V = V;
        segmented_pc.N = N;
        segmented_pc.labels.resize(V.cols());
        segmented_pc.labels.setZero();

        // Dummy implementation: assign all points to a single class
        SemanticClass default_class("default", 0);
        default_class.vertex_density = 1.0f;
        default_class.smoothness = 0.5f;
        default_class.feature_importance = 1.0f;
        default_class.enable_detail_preservation = true;

        segmented_pc.classes[0] = default_class;
        segmented_pc.class_names.push_back("default");

        return true;
    }

    bool generateMeshFromSegmentedPC(const SegmentedPointCloud &segmented_pc, MultiResolutionHierarchy &mRes, const std::vector<RegionMeshParams> &region_params) {
        // Dummy implementation: just create a simple mesh
        (void)segmented_pc;
        (void)region_params;

        // Create a simple cube mesh for demonstration
        MatrixXf V(3, 8);
        V << -1, -1, 1, 1, -1, -1, 1, 1,
             -1, -1, -1, -1, 1, 1, 1, 1,
             -1, 1, 1, -1, 1, -1, -1, 1;

        MatrixXu F(3, 12);
        F << 0, 1, 2, 0, 2, 3,
             0, 3, 4, 0, 4, 1,
             1, 4, 5, 1, 5, 2,
             2, 5, 6, 2, 6, 3,
             3, 6, 7, 3, 7, 4,
             4, 7, 5, 4, 5, 1;

        mRes.setV(std::move(V));
        mRes.setF(std::move(F));
        mRes.build();

        return true;
    }

    bool autoDetermineRegionParams(const SegmentedPointCloud &segmented_pc, std::vector<RegionMeshParams> &region_params) {
        // Dummy implementation: return default parameters for all regions
        RegionMeshParams default_params;
        region_params.push_back(default_params);
        return true;
    }

    void addSemanticClass(const SemanticClass &cls) {
        m_semantic_classes[cls.id] = cls;
    }

    const std::map<uint32_t, PointCloudSegmentation::SemanticClass> &getSemanticClasses() const {
        return m_semantic_classes;
    }

    void setRegionSemanticClass(uint32_t region_id, uint32_t class_id) {
        m_region_class_map[region_id] = class_id;
    }

    uint32_t getRegionSemanticClass(uint32_t region_id) const {
        auto it = m_region_class_map.find(region_id);
        if (it != m_region_class_map.end()) {
            return it->second;
        }
        return 0;
    }

    bool saveSegmentedPointCloud(const std::string &filename, const SegmentedPointCloud &segmented_pc) {
        std::ofstream out(filename);
        if (!out.is_open()) {
            return false;
        }

        out << "# Point cloud with semantic labels\n";
        out << "# Format: x y z nx ny nz label class_name\n";

        for (uint32_t i = 0; i < segmented_pc.V.cols(); ++i) {
            Vector3f p = segmented_pc.V.col(i);
            Vector3f n = segmented_pc.N.col(i);
            uint32_t label = segmented_pc.labels[i];
            std::string class_name = segmented_pc.class_names[label];

            out << p.x() << " " << p.y() << " " << p.z() << " ";
            out << n.x() << " " << n.y() << " " << n.z() << " ";
            out << label << " " << class_name << std::endl;
        }

        out.close();
        return true;
    }

    bool loadSegmentedPointCloud(const std::string &filename, SegmentedPointCloud &segmented_pc) {
        std::ifstream in(filename);
        if (!in.is_open()) {
            return false;
        }

        std::vector<Vector3f> points;
        std::vector<Vector3f> normals;
        std::vector<uint32_t> labels;
        std::map<uint32_t, std::string> class_map;

        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }

            std::istringstream iss(line);
            Vector3f p, n;
            uint32_t label;
            std::string class_name;

            if (iss >> p.x() >> p.y() >> p.z() >> n.x() >> n.y() >> n.z() >> label >> class_name) {
                points.push_back(p);
                normals.push_back(n);
                labels.push_back(label);
                class_map[label] = class_name;
            }
        }

        in.close();

        uint32_t num_points = points.size();
        segmented_pc.V.resize(3, num_points);
        segmented_pc.N.resize(3, num_points);
        segmented_pc.labels.resize(num_points);

        for (uint32_t i = 0; i < num_points; ++i) {
            segmented_pc.V.col(i) = points[i];
            segmented_pc.N.col(i) = normals[i];
            segmented_pc.labels[i] = labels[i];
        }

        for (const auto &pair : class_map) {
            SemanticClass cls(pair.second, pair.first);
            segmented_pc.classes[pair.first] = cls;
            segmented_pc.class_names.push_back(pair.second);
        }

        return true;
    }

private:
    std::map<uint32_t, SemanticClass> m_semantic_classes;
    std::map<uint32_t, uint32_t> m_region_class_map;
};

// Public methods
PointCloudSegmentation::PointCloudSegmentation() : m_impl(new Impl()) {}

PointCloudSegmentation::~PointCloudSegmentation() {
    delete m_impl;
}

bool PointCloudSegmentation::loadPointCloud(const std::string &filename, MatrixXf &V, MatrixXf &N) {
    return m_impl->loadPointCloud(filename, V, N);
}

bool PointCloudSegmentation::segmentPointCloud(const MatrixXf &V, const MatrixXf &N, SegmentedPointCloud &segmented_pc) {
    return m_impl->segmentPointCloud(V, N, segmented_pc);
}

bool PointCloudSegmentation::generateMeshFromSegmentedPC(const SegmentedPointCloud &segmented_pc, MultiResolutionHierarchy &mRes, const std::vector<RegionMeshParams> &region_params) {
    return m_impl->generateMeshFromSegmentedPC(segmented_pc, mRes, region_params);
}

bool PointCloudSegmentation::autoDetermineRegionParams(const SegmentedPointCloud &segmented_pc, std::vector<RegionMeshParams> &region_params) {
    return m_impl->autoDetermineRegionParams(segmented_pc, region_params);
}

void PointCloudSegmentation::addSemanticClass(const SemanticClass &cls) {
    m_impl->addSemanticClass(cls);
}

const std::map<uint32_t, PointCloudSegmentation::SemanticClass> &PointCloudSegmentation::getSemanticClasses() const {
    return m_impl->getSemanticClasses();
}

void PointCloudSegmentation::setRegionSemanticClass(uint32_t region_id, uint32_t class_id) {
    m_impl->setRegionSemanticClass(region_id, class_id);
}

uint32_t PointCloudSegmentation::getRegionSemanticClass(uint32_t region_id) const {
    return m_impl->getRegionSemanticClass(region_id);
}

bool PointCloudSegmentation::saveSegmentedPointCloud(const std::string &filename, const SegmentedPointCloud &segmented_pc) {
    return m_impl->saveSegmentedPointCloud(filename, segmented_pc);
}

bool PointCloudSegmentation::loadSegmentedPointCloud(const std::string &filename, SegmentedPointCloud &segmented_pc) {
    return m_impl->loadSegmentedPointCloud(filename, segmented_pc);
}
