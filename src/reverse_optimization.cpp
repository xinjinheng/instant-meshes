/*
    reverse_optimization.cpp: Mesh generation reverse optimization mechanism

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "reverse_optimization.h"
#include "hierarchy.h"
#include "field.h"
#include "extract.h"
#include <Eigen/Dense>
#include <vector>
#include <map>
#include <deque>
#include <algorithm>
#include <cmath>

using namespace Eigen;

// Private implementation class
class ReverseOptimization::Impl {
public:
    Impl() : m_max_levels(10), m_current_level(0) {}

    ~Impl() {}

    bool initialize(uint32_t max_levels) {
        if (max_levels < 10) {
            return false;
        }
        m_max_levels = max_levels;
        m_history.clear();
        m_current_level = 0;
        return true;
    }

    bool recordUserAdjustments(const std::vector<UserAdjustment> &adjustments) {
        OptimizationHistory history_entry;
        history_entry.level = m_current_level;
        history_entry.adjustments = adjustments;
        history_entry.timestamp = 0;
        history_entry.error = 0.0f;

        // Dummy implementation: use default parameters
        OptimizationParams default_params;
        history_entry.params = default_params;

        m_history.push_back(history_entry);

        // Increment current level, wrapping around if necessary
        m_current_level = (m_current_level + 1) % m_max_levels;

        return true;
    }

    bool deriveOptimalParameters(const MultiResolutionHierarchy &mRes, OptimizationParams &optimal_params) {
        // Dummy implementation: return default parameters
        (void)mRes;
        optimal_params = OptimizationParams();
        return true;
    }

    bool applyReverseOptimization(MultiResolutionHierarchy &mRes, uint32_t target_level) {
        // Dummy implementation: just return true
        (void)mRes;
        (void)target_level;
        return true;
    }

    const std::vector<ReverseOptimization::OptimizationHistory> &getOptimizationHistory() const {
        return m_history;
    }

    bool backtrackToLevel(uint32_t level, OptimizationParams &params) {
        if (level >= m_max_levels) {
            return false;
        }

        // Find the most recent history entry at the specified level
        for (auto it = m_history.rbegin(); it != m_history.rend(); ++it) {
            if (it->level == level) {
                params = it->params;
                return true;
            }
        }

        // If no entry found, return default parameters
        params = OptimizationParams();
        return false;
    }

    void clearHistory() {
        m_history.clear();
        m_current_level = 0;
    }

    bool setMaxLevels(uint32_t max_levels) {
        if (max_levels < 10) {
            return false;
        }
        m_max_levels = max_levels;
        return true;
    }

    uint32_t getMaxLevels() const {
        return m_max_levels;
    }

    Float computeMeshError(const MultiResolutionHierarchy &original_mesh, const MultiResolutionHierarchy &adjusted_mesh) const {
        const MatrixXf &V_original = original_mesh.V();
        const MatrixXf &V_adjusted = adjusted_mesh.V();

        if (V_original.cols() != V_adjusted.cols()) {
            return std::numeric_limits<Float>::max();
        }

        Float error = 0.0f;
        for (uint32_t i = 0; i < V_original.cols(); ++i) {
            Vector3f diff = V_adjusted.col(i) - V_original.col(i);
            error += diff.squaredNorm();
        }

        return std::sqrt(error / V_original.cols());
    }

    bool trainModel(const std::vector<std::pair<MultiResolutionHierarchy, std::vector<UserAdjustment>>> &training_data) {
        // Dummy implementation: just return true
        (void)training_data;
        return true;
    }

private:
    uint32_t m_max_levels;
    uint32_t m_current_level;
    std::vector<OptimizationHistory> m_history;
};

// Public methods
ReverseOptimization::ReverseOptimization() : m_impl(new Impl()) {}

ReverseOptimization::~ReverseOptimization() {
    delete m_impl;
}

bool ReverseOptimization::initialize(uint32_t max_levels) {
    return m_impl->initialize(max_levels);
}

bool ReverseOptimization::recordUserAdjustments(const std::vector<UserAdjustment> &adjustments) {
    return m_impl->recordUserAdjustments(adjustments);
}

bool ReverseOptimization::deriveOptimalParameters(const MultiResolutionHierarchy &mRes, OptimizationParams &optimal_params) {
    return m_impl->deriveOptimalParameters(mRes, optimal_params);
}

bool ReverseOptimization::applyReverseOptimization(MultiResolutionHierarchy &mRes, uint32_t target_level) {
    return m_impl->applyReverseOptimization(mRes, target_level);
}

const std::vector<ReverseOptimization::OptimizationHistory> &ReverseOptimization::getOptimizationHistory() const {
    return m_impl->getOptimizationHistory();
}

bool ReverseOptimization::backtrackToLevel(uint32_t level, OptimizationParams &params) {
    return m_impl->backtrackToLevel(level, params);
}

void ReverseOptimization::clearHistory() {
    m_impl->clearHistory();
}

bool ReverseOptimization::setMaxLevels(uint32_t max_levels) {
    return m_impl->setMaxLevels(max_levels);
}

uint32_t ReverseOptimization::getMaxLevels() const {
    return m_impl->getMaxLevels();
}

Float ReverseOptimization::computeMeshError(const MultiResolutionHierarchy &original_mesh, const MultiResolutionHierarchy &adjusted_mesh) const {
    return m_impl->computeMeshError(original_mesh, adjusted_mesh);
}

bool ReverseOptimization::trainModel(const std::vector<std::pair<MultiResolutionHierarchy, std::vector<UserAdjustment>>> &training_data) {
    return m_impl->trainModel(training_data);
}
