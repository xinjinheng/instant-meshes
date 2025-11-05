/*
    collaborative_editing.cpp: Real-time collaborative editing module

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "collaborative_editing.h"
#include "hierarchy.h"
#include <vector>
#include <queue>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <sstream>
#include <iomanip>
#include <zlib.h>

using namespace Eigen;

// Private implementation class
class CollaborativeEditing::Impl {
public:
    Impl() : m_connected(false), m_policy(CR_TIMESTAMP) {}

    bool initialize(const std::string &server_address, uint16_t port, const std::string &user_id) {
        m_server_address = server_address;
        m_port = port;
        m_user_id = user_id;
        return true;
    }

    bool connect() {
        // Dummy implementation: just set connected to true
        m_connected = true;
        return true;
    }

    void disconnect() {
        m_connected = false;
    }

    bool isConnected() const {
        return m_connected;
    }

    bool sendOperation(const Operation &op) {
        if (!m_connected) return false;

        // Dummy implementation: just add to queue
        std::lock_guard<std::mutex> lock(m_queue_mutex);
        m_operation_queue.push(op);
        m_condition.notify_one();
        return true;
    }

    int receiveOperations(std::vector<Operation> &ops) {
        if (!m_connected) return 0;

        std::lock_guard<std::mutex> lock(m_queue_mutex);
        int count = 0;
        while (!m_operation_queue.empty()) {
            ops.push_back(m_operation_queue.front());
            m_operation_queue.pop();
            count++;
        }
        return count;
    }

    bool applyOperation(const Operation &op, MultiResolutionHierarchy &mRes) {
        // Dummy implementation: just return true
        (void)op;
        (void)mRes;
        return true;
    }

    Operation resolveConflict(const Operation &op1, const Operation &op2, ConflictResolutionPolicy policy) {
        // Dummy implementation: return the operation with the later timestamp
        if (op1.timestamp > op2.timestamp) {
            return op1;
        } else {
            return op2;
        }
    }

    void setConflictResolutionPolicy(ConflictResolutionPolicy policy) {
        m_policy = policy;
    }

    ConflictResolutionPolicy getConflictResolutionPolicy() const {
        return m_policy;
    }

    void registerOperationCallback(std::function<void(const Operation &)> callback) {
        m_callbacks.push_back(callback);
    }

    void unregisterAllCallbacks() {
        m_callbacks.clear();
    }

private:
    std::string m_server_address;
    uint16_t m_port;
    std::string m_user_id;
    bool m_connected;
    ConflictResolutionPolicy m_policy;
    std::queue<Operation> m_operation_queue;
    std::mutex m_queue_mutex;
    std::condition_variable m_condition;
    std::vector<std::function<void(const Operation &)>> m_callbacks;
};

// Public methods
CollaborativeEditing::CollaborativeEditing() : m_impl(new Impl()) {}

CollaborativeEditing::~CollaborativeEditing() {
    delete m_impl;
}

bool CollaborativeEditing::initialize(const std::string &server_address, uint16_t port, const std::string &user_id) {
    return m_impl->initialize(server_address, port, user_id);
}

bool CollaborativeEditing::connect() {
    return m_impl->connect();
}

void CollaborativeEditing::disconnect() {
    m_impl->disconnect();
}

bool CollaborativeEditing::isConnected() const {
    return m_impl->isConnected();
}

bool CollaborativeEditing::sendOperation(const Operation &op) {
    return m_impl->sendOperation(op);
}

int CollaborativeEditing::receiveOperations(std::vector<Operation> &ops) {
    return m_impl->receiveOperations(ops);
}

bool CollaborativeEditing::applyOperation(const Operation &op, MultiResolutionHierarchy &mRes) {
    return m_impl->applyOperation(op, mRes);
}

CollaborativeEditing::Operation CollaborativeEditing::resolveConflict(const Operation &op1, const Operation &op2, ConflictResolutionPolicy policy) {
    return m_impl->resolveConflict(op1, op2, policy);
}

void CollaborativeEditing::setConflictResolutionPolicy(ConflictResolutionPolicy policy) {
    m_impl->setConflictResolutionPolicy(policy);
}

CollaborativeEditing::ConflictResolutionPolicy CollaborativeEditing::getConflictResolutionPolicy() const {
    return m_impl->getConflictResolutionPolicy();
}

void CollaborativeEditing::registerOperationCallback(std::function<void(const Operation &)> callback) {
    m_impl->registerOperationCallback(callback);
}

void CollaborativeEditing::unregisterAllCallbacks() {
    m_impl->unregisterAllCallbacks();
}

// Operation serialization
std::string CollaborativeEditing::Operation::serialize() const {
    std::ostringstream oss;
    oss << id << " " << timestamp << " " << user_id << " " << type << " ";
    oss << indices.size() << " ";
    for (uint32_t idx : indices) {
        oss << idx << " ";
    }
    oss << data.size() << " ";
    for (int i = 0; i < data.size(); i++) {
        oss << data[i] << " ";
    }
    oss << metadata;
    return oss.str();
}

CollaborativeEditing::Operation CollaborativeEditing::Operation::deserialize(const std::string &data) {
    Operation op;
    std::istringstream iss(data);
    iss >> op.id >> op.timestamp >> op.user_id >> (int&)op.type;
    
    size_t indices_size;
    iss >> indices_size;
    op.indices.resize(indices_size);
    for (size_t i = 0; i < indices_size; i++) {
        iss >> op.indices[i];
    }
    
    size_t data_size;
    iss >> data_size;
    op.data.resize(data_size);
    for (size_t i = 0; i < data_size; i++) {
        iss >> op.data[i];
    }
    
    std::getline(iss, op.metadata);
    // Remove leading whitespace
    if (!op.metadata.empty() && op.metadata[0] == ' ') {
        op.metadata = op.metadata.substr(1);
    }
    
    return op;
}

// Data compression
std::string CollaborativeEditing::compressData(const std::string &data) {
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    
    if (deflateInit(&zs, Z_BEST_COMPRESSION) != Z_OK) {
        return data; // Return original data if compression fails
    }
    
    zs.next_in = (Bytef*)data.data();
    zs.avail_in = data.size();
    
    int ret;
    char outbuffer[32768];
    std::string outstring;
    
    do {
        zs.next_out = (Bytef*)outbuffer;
        zs.avail_out = sizeof(outbuffer);
        
        ret = deflate(&zs, Z_FINISH);
        
        if (outstring.size() < zs.total_out) {
            outstring.append(outbuffer, zs.total_out - outstring.size());
        }
    } while (ret == Z_OK);
    
    deflateEnd(&zs);
    
    if (ret != Z_STREAM_END) {
        return data; // Return original data if compression fails
    }
    
    return outstring;
}

std::string CollaborativeEditing::decompressData(const std::string &compressed_data) {
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    
    if (inflateInit(&zs) != Z_OK) {
        return compressed_data; // Return original data if decompression fails
    }
    
    zs.next_in = (Bytef*)compressed_data.data();
    zs.avail_in = compressed_data.size();
    
    int ret;
    char outbuffer[32768];
    std::string outstring;
    
    do {
        zs.next_out = (Bytef*)outbuffer;
        zs.avail_out = sizeof(outbuffer);
        
        ret = inflate(&zs, 0);
        
        if (outstring.size() < zs.total_out) {
            outstring.append(outbuffer, zs.total_out - outstring.size());
        }
    } while (ret == Z_OK);
    
    inflateEnd(&zs);
    
    if (ret != Z_STREAM_END) {
        return compressed_data; // Return original data if decompression fails
    }
    
    return outstring;
}
