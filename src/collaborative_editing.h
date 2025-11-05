/*
    collaborative_editing.h: Real-time collaborative editing module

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
#include <functional>

/**
 * @brief Real-time collaborative editing module
 * 
 * This module supports multi-user simultaneous editing of the same mesh,
 * handling operation conflicts, data synchronization (latency < 100ms),
 * and efficient large mesh data transmission.
 */
class CollaborativeEditing {
public:
    /**
     * @brief Operation types for collaborative editing
     */
    enum OperationType {
        OP_VERTEX_MOVE,
        OP_FACE_ADD,
        OP_FACE_REMOVE,
        OP_PARAMETER_CHANGE,
        OP_FIELD_EDIT,
        OP_MESH_REPLACE
    };

    /**
     * @brief Operation structure for collaborative editing
     */
    struct Operation {
        uint64_t id;              // Unique operation ID
        uint64_t timestamp;       // Operation timestamp
        std::string user_id;      // User ID who performed the operation
        OperationType type;       // Operation type
        std::vector<uint32_t> indices; // Indices affected by the operation
        VectorXf data;            // Operation data
        std::string metadata;     // Additional metadata

        // Serialization methods
        std::string serialize() const;
        static Operation deserialize(const std::string &data);
    };

    /**
     * @brief Conflict resolution policy
     */
    enum ConflictResolutionPolicy {
        CR_TIMESTAMP,   // Last write wins (timestamp-based)
        CR_USER_PRIORITY, // User priority-based
        CR_OPERATION_TYPE // Operation type priority-based
    };

    /**
     * @brief Constructor
     */
    CollaborativeEditing();

    /**
     * @brief Destructor
     */
    ~CollaborativeEditing();

    /**
     * @brief Initialize the collaborative editing module
     * 
     * @param server_address Server address
     * @param port Server port
     * @param user_id User ID for this client
     * @return true if initialization was successful
     */
    bool initialize(const std::string &server_address, uint16_t port, const std::string &user_id);

    /**
     * @brief Connect to the collaborative editing server
     * 
     * @return true if connection was successful
     */
    bool connect();

    /**
     * @brief Disconnect from the collaborative editing server
     */
    void disconnect();

    /**
     * @brief Check if connected to the server
     * 
     * @return true if connected
     */
    bool isConnected() const;

    /**
     * @brief Send an operation to the server
     * 
     * @param op Operation to send
     * @return true if operation was sent successfully
     */
    bool sendOperation(const Operation &op);

    /**
     * @brief Receive operations from the server
     * 
     * @param ops Vector to store received operations
     * @return Number of operations received
     */
    int receiveOperations(std::vector<Operation> &ops);

    /**
     * @brief Apply an operation to the local mesh
     * 
     * @param op Operation to apply
     * @param mRes Multi-resolution hierarchy to modify
     * @return true if operation was applied successfully
     */
    bool applyOperation(const Operation &op, MultiResolutionHierarchy &mRes);

    /**
     * @brief Resolve conflicts between operations
     * 
     * @param op1 First operation
     * @param op2 Second operation
     * @param policy Conflict resolution policy
     * @return Resolved operation
     */
    Operation resolveConflict(const Operation &op1, const Operation &op2, ConflictResolutionPolicy policy);

    /**
     * @brief Set the conflict resolution policy
     * 
     * @param policy Conflict resolution policy
     */
    void setConflictResolutionPolicy(ConflictResolutionPolicy policy);

    /**
     * @brief Get the current conflict resolution policy
     * 
     * @return Conflict resolution policy
     */
    ConflictResolutionPolicy getConflictResolutionPolicy() const;

    /**
     * @brief Register a callback for operation reception
     * 
     * @param callback Callback function
     */
    void registerOperationCallback(std::function<void(const Operation &)> callback);

    /**
     * @brief Unregister all operation callbacks
     */
    void unregisterAllCallbacks();

    /**
     * @brief Compress operation data for efficient transmission
     * 
     * @param data Original data
     * @return Compressed data
     */
    static std::string compressData(const std::string &data);

    /**
     * @brief Decompress operation data
     * 
     * @param compressed_data Compressed data
     * @return Original data
     */
    static std::string decompressData(const std::string &compressed_data);

private:
    class Impl;
    Impl *m_impl;
};
