/*
    common.h -- commonly used definitions, header files and inline functions

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#pragma once

#if defined(_WIN32)
    #define NOMINMAX
    #pragma warning(disable: 4244 4018 4100 4610 4510 4127 4512 4146 4267 4503 4800 4706)
#endif

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <atomic>
#include <tbb/tbb.h>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <fstream>
#include <ctime>
#include <stacktrace>
#include <filesystem>

#define PARALLELIZE
#define SINGLE_PRECISION
#define GRAIN_SIZE 1024

/* Application precision -- can be set to single or double precision */
#if defined(SINGLE_PRECISION)
typedef float Float;
#else
typedef double Float;
#endif

/* Useful Eigen typedefs based on the current precision */
typedef Eigen::Matrix<int32_t, 2, 1>                            Vector2i;
typedef Eigen::Matrix<int32_t, 3, 1>                            Vector3i;
typedef Eigen::Matrix<int32_t, 4, 1>                            Vector4i;
typedef Eigen::Matrix<uint32_t, 2, 1>                           Vector2u;
typedef Eigen::Matrix<uint32_t, 3, 1>                           Vector3u;
typedef Eigen::Matrix<uint32_t, 4, 1>                           Vector4u;
typedef Eigen::Matrix<uint8_t, 4, 1>                            Vector4u8;
typedef Eigen::Matrix<Float, 2, 1>                              Vector2f;
typedef Eigen::Matrix<Float, 3, 1>                              Vector3f;
typedef Eigen::Matrix<Float, 4, 1>                              Vector4f;
typedef Eigen::Matrix<int32_t, Eigen::Dynamic, 1>               VectorXi;
typedef Eigen::Matrix<uint32_t, Eigen::Dynamic, 1>              VectorXu;
typedef Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>               VectorXu8;
typedef Eigen::Matrix<bool, Eigen::Dynamic, 1>                  VectorXb;
typedef Eigen::Matrix<Float, Eigen::Dynamic, 1>                 VectorXf;
typedef Eigen::Matrix<int32_t, Eigen::Dynamic, Eigen::Dynamic>  MatrixXi;
typedef Eigen::Matrix<uint32_t, Eigen::Dynamic, Eigen::Dynamic> MatrixXu;
typedef Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>  MatrixXu8;
typedef Eigen::Matrix<Float, Eigen::Dynamic, Eigen::Dynamic>    MatrixXf;
typedef Eigen::Matrix<Float, 2, 2>                              Matrix2f;
typedef Eigen::Matrix<Float, 3, 3>                              Matrix3f;
typedef Eigen::Matrix<Float, 4, 4>                              Matrix4f;

using std::cout;
using std::cerr;
using std::endl;
using namespace std::placeholders;

/* Exception classes */
class NullPointerException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ResourceLoadException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class NetworkException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ParallelExecutionException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class InvalidInputException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/* SafePtr template class for automatic null value checking */
template <typename T>
class SafePtr {
public:
    SafePtr() : m_ptr(nullptr) {}
    SafePtr(T* ptr) : m_ptr(ptr) {}
    SafePtr(std::unique_ptr<T>&& ptr) : m_ptr(ptr.release()) {}
    SafePtr(const SafePtr& other) = delete;
    SafePtr(SafePtr&& other) noexcept : m_ptr(other.m_ptr) {
        other.m_ptr = nullptr;
    }
    
    ~SafePtr() {
        delete m_ptr;
    }
    
    SafePtr& operator=(const SafePtr& other) = delete;
    SafePtr& operator=(SafePtr&& other) noexcept {
        if (this != &other) {
            delete m_ptr;
            m_ptr = other.m_ptr;
            other.m_ptr = nullptr;
        }
        return *this;
    }
    
    T& operator*() const {
        checkNull();
        return *m_ptr;
    }
    
    T* operator->() const {
        checkNull();
        return m_ptr;
    }
    
    T* get() const {
        return m_ptr;
    }
    
    explicit operator bool() const {
        return m_ptr != nullptr;
    }
    
    void reset(T* ptr = nullptr) {
        delete m_ptr;
        m_ptr = ptr;
    }
    
private:
    void checkNull() const {
        if (!m_ptr) {
            throw NullPointerException("SafePtr: Attempt to access null pointer");
        }
    }
    
    T* m_ptr;
};

/* A callback to inform the GUI about progress of an operation */
typedef std::function<void(const std::string &, Float)> ProgressCallback;

#define PROGRESS_BLKSIZE (1 << 18)
#define SHOW_PROGRESS(i, maxval, text) \
    if (progress && (i % PROGRESS_BLKSIZE) == 0) \
        progress(text, -PROGRESS_BLKSIZE / (Float) maxval)

#define PROGRESS_SHIFT 18u
#define SHOW_PROGRESS_RANGE(range, maxval, text) \
    if (progress && range.begin() > 0) { \
        uint32_t nUpdates = (range.end() >> PROGRESS_SHIFT) - ((range.begin() - 1) >> PROGRESS_SHIFT); \
        if (nUpdates > 0) { \
            const uint32_t nUpdatesTotal = (uint32_t) (maxval) / (1 << PROGRESS_SHIFT); \
            progress(text, - (float) nUpdates / (float) nUpdatesTotal); \
        } \
    }

/* Log levels */
enum class LogLevel {
    DEBUG,
    INFO,
    WARN,
    ERROR
};

/* Log class for multi-level logging with stack tracing */
class Log {
public:
    static void initialize(const std::string& logFile = "") {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (logFile.empty()) {
            m_logFile = "instant_meshes.log";
        } else {
            m_logFile = logFile;
        }
    }
    
    template <typename... Args>
    static void debug(const std::string& format, Args&&... args) {
        log(LogLevel::DEBUG, format, std::forward<Args>(args)...);
    }
    
    template <typename... Args>
    static void info(const std::string& format, Args&&... args) {
        log(LogLevel::INFO, format, std::forward<Args>(args)...);
    }
    
    template <typename... Args>
    static void warn(const std::string& format, Args&&... args) {
        log(LogLevel::WARN, format, std::forward<Args>(args)...);
    }
    
    template <typename... Args>
    static void error(const std::string& format, Args&&... args) {
        log(LogLevel::ERROR, format, std::forward<Args>(args)...);
    }
    
    static void setLogLevel(LogLevel level) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_logLevel = level;
    }
    
private:
    static std::string formatLogMessage(LogLevel level, const std::string& message) {
        auto now = std::chrono::system_clock::now();
        std::time_t now_time = std::chrono::system_clock::to_time_t(now);
        std::tm now_tm;
        localtime_s(&now_tm, &now_time);
        
        char time_buffer[20];
        std::strftime(time_buffer, sizeof(time_buffer), "%Y-%m-%d %H:%M:%S", &now_tm);
        
        const char* level_str;
        switch (level) {
            case LogLevel::DEBUG: level_str = "DEBUG";
                break;
            case LogLevel::INFO: level_str = "INFO";
                break;
            case LogLevel::WARN: level_str = "WARN";
                break;
            case LogLevel::ERROR: level_str = "ERROR";
                break;
        }
        
        return std::string(time_buffer) + " [" + level_str + "]: " + message;
    }
    
    static std::string getStackTrace() {
        std::ostringstream oss;
        oss << "Stack trace:" << std::endl;
        
        auto trace = std::stacktrace::current();
        for (size_t i = 1; i < trace.size(); ++i) {
            oss << "  " << trace[i].source_file() << ":" << trace[i].source_line() << " - " << trace[i].description() << std::endl;
        }
        
        return oss.str();
    }
    
    template <typename... Args>
    static void log(LogLevel level, const std::string& format, Args&&... args) {
        std::lock_guard<std::mutex> lock(m_mutex);
        
        if (level < m_logLevel) {
            return;
        }
        
        char buffer[1024];
        std::snprintf(buffer, sizeof(buffer), format.c_str(), std::forward<Args>(args)...);
        
        std::string message = formatLogMessage(level, buffer);
        
        // Print to console
        if (level == LogLevel::ERROR) {
            std::cerr << message << std::endl;
        } else {
            std::cout << message << std::endl;
        }
        
        // Write to log file
        std::ofstream ofs(m_logFile, std::ios_base::app);
        if (ofs.is_open()) {
            ofs << message << std::endl;
            
            // Add stack trace for ERROR level
            if (level == LogLevel::ERROR) {
                ofs << getStackTrace() << std::endl;
            }
            
            ofs.close();
        }
    }
    
    static std::string m_logFile;
    static LogLevel m_logLevel;
    static std::mutex m_mutex;
};

/* Initialize static members */
inline std::string Log::m_logFile = "instant_meshes.log";
inline LogLevel Log::m_logLevel = LogLevel::INFO;
inline std::mutex Log::m_mutex;


#if defined(_WIN32)
#define RCPOVERFLOW_FLT   2.93873587705571876e-39f
#define RCPOVERFLOW_DBL   5.56268464626800345e-309
#else
#define RCPOVERFLOW_FLT   0x1p-128f
#define RCPOVERFLOW_DBL   0x1p-1024
#endif

#if defined(SINGLE_PRECISION)
#define RCPOVERFLOW RCPOVERFLOW_FLT
#else
#define RCPOVERFLOW RCPOVERFLOW_DBL
#endif

/* Numerical stability utilities */
inline bool isNumericallyStable(Float value) {
    return !std::isnan(value) && !std::isinf(value);
}

inline Float safeDivide(Float numerator, Float denominator, Float fallback = 0.0f) {
    if (std::abs(denominator) < std::numeric_limits<Float>::epsilon()) {
        Log::warn("safeDivide: Division by zero or near-zero value. Numerator: %f, Denominator: %f", numerator, denominator);
        return fallback;
    }
    Float result = numerator / denominator;
    if (!isNumericallyStable(result)) {
        Log::warn("safeDivide: Result is NaN or infinity. Numerator: %f, Denominator: %f", numerator, denominator);
        return fallback;
    }
    return result;
}

inline Float safeSqrt(Float value, Float fallback = 0.0f) {
    if (value < 0.0f) {
        Log::warn("safeSqrt: Attempt to compute square root of negative value: %f", value);
        return fallback;
    }
    Float result = std::sqrt(value);
    if (!isNumericallyStable(result)) {
        Log::warn("safeSqrt: Result is NaN or infinity for value: %f", value);
        return fallback;
    }
    return result;
}

inline Float safeExp(Float value, Float fallback = std::numeric_limits<Float>::max()) {
    if (value > std::log(std::numeric_limits<Float>::max())) {
        Log::warn("safeExp: Exponent too large, would overflow: %f", value);
        return fallback;
    }
    Float result = std::exp(value);
    if (!isNumericallyStable(result)) {
        Log::warn("safeExp: Result is NaN or infinity for value: %f", value);
        return fallback;
    }
    return result;
}

inline Float safeLog(Float value, Float fallback = -std::numeric_limits<Float>::max()) {
    if (value <= 0.0f) {
        Log::warn("safeLog: Attempt to compute logarithm of non-positive value: %f", value);
        return fallback;
    }
    Float result = std::log(value);
    if (!isNumericallyStable(result)) {
        Log::warn("safeLog: Result is NaN or infinity for value: %f", value);
        return fallback;
    }
    return result;
}

template <typename TimeT = std::chrono::milliseconds> class Timer {
public:
    Timer() {
        start = std::chrono::system_clock::now();
    }

    size_t value() const {
        auto now = std::chrono::system_clock::now();
        auto duration = std::chrono::duration_cast<TimeT>(now - start);
        return (size_t) duration.count();
    }

    size_t reset() {
        auto now = std::chrono::system_clock::now();
        auto duration = std::chrono::duration_cast<TimeT>(now - start);
        start = now;
        return (size_t) duration.count();
    }
private:
    std::chrono::system_clock::time_point start;
};

inline std::string timeString(double time, bool precise = false) {
    if (std::isnan(time) || std::isinf(time))
        return "inf";

    std::string suffix = "ms";
    if (time > 1000) {
        time /= 1000; suffix = "s";
        if (time > 60) {
            time /= 60; suffix = "m";
            if (time > 60) {
                time /= 60; suffix = "h";
                if (time > 12) {
                    time /= 12; suffix = "d";
                }
            }
        }
    }

    std::ostringstream os;
    os << std::setprecision(precise ? 4 : 1)
       << std::fixed << time << suffix;

    return os.str();
}

inline std::string memString(size_t size, bool precise = false) {
    double value = (double) size;
    const char *suffixes[] = {
        "B", "KiB", "MiB", "GiB", "TiB", "PiB"
    };
    int suffix = 0;
    while (suffix < 5 && value > 1024.0f) {
        value /= 1024.0f; ++suffix;
    }

    std::ostringstream os;
    os << std::setprecision(suffix == 0 ? 0 : (precise ? 4 : 1))
       << std::fixed << value << " " << suffixes[suffix];

    return os.str();
}

template <typename Matrix> inline size_t sizeInBytes(const Matrix &matrix) {
    return matrix.size() * sizeof(typename Matrix::Scalar);
}

inline bool atomicCompareAndExchange(volatile uint32_t *v, uint32_t newValue, uint32_t oldValue) {
#if defined(_WIN32)
    return _InterlockedCompareExchange(
        reinterpret_cast<volatile long *>(v), (long) newValue, (long) oldValue) == (long) oldValue;
#else
    return __sync_bool_compare_and_swap(v, oldValue, newValue);
#endif
}

inline uint32_t atomicAdd(volatile uint32_t *dst, uint32_t delta) {
#if defined(_MSC_VER)
    return _InterlockedExchangeAdd(reinterpret_cast<volatile long *>(dst), delta) + delta;
#else
    return __sync_add_and_fetch(dst, delta);
#endif
}

inline float atomicAdd(volatile float *dst, float delta) {
    union bits { float f; uint32_t i; };
    bits oldVal, newVal;
    do {
#if defined(__i386__) || defined(__amd64__)
        __asm__ __volatile__ ("pause\n");
#endif
        oldVal.f = *dst;
        newVal.f = oldVal.f + delta;
    } while (!atomicCompareAndExchange((volatile uint32_t *) dst, newVal.i, oldVal.i));
    return newVal.f;
}

/// Always-positive modulo function, Float precision version (assumes b > 0)
inline Float modulo(Float a, Float b) {
    Float r = std::fmod(a, b);
    return (r < 0.0) ? r+b : r;
}

/// Always-positive modulo function (assumes b > 0)
inline int32_t modulo(int32_t a, int32_t b) {
    int32_t r = a % b;
    return (r < 0) ? r+b : r;
}

inline float fast_acos(float x) {
    float negate = float(x < 0.0f);
    x = std::abs(x);
    float ret = -0.0187293f;
    ret *= x; ret = ret + 0.0742610f;
    ret *= x; ret = ret - 0.2121144f;
    ret *= x; ret = ret + 1.5707288f;
    ret = ret * std::sqrt(1.0f - x);
    ret = ret - 2.0f * negate * ret;
    return negate * (float) M_PI + ret;
}

template<typename T, typename U> inline T union_cast(const U &val) {
    union { U u; T t; } tmp = {val};
    return tmp.t;
}

inline Float signum(Float value) {
    return std::copysign((Float) 1, value);
}

inline void coordinate_system(const Vector3f &a, Vector3f &b, Vector3f &c) {
    if (std::abs(a.x()) > std::abs(a.y())) {
        Float invLen = 1.0f / std::sqrt(a.x() * a.x() + a.z() * a.z());
        c = Vector3f(a.z() * invLen, 0.0f, -a.x() * invLen);
    } else {
        Float invLen = 1.0f / std::sqrt(a.y() * a.y() + a.z() * a.z());
        c = Vector3f(0.0f, a.z() * invLen, -a.y() * invLen);
    }
    b = c.cross(a);
}

class ordered_lock {
public:
    ordered_lock() : next_ticket(0), counter(0) {}
    void lock() {
        std::unique_lock<std::mutex> acquire(cvar_lock);
        unsigned int ticket = next_ticket++;
        while (ticket != counter)
            cvar.wait(acquire);
    }
    void unlock() {
        std::unique_lock<std::mutex> acquire(cvar_lock);
        counter++;
        cvar.notify_all();
    }
protected:
    std::condition_variable  cvar;
    std::mutex               cvar_lock;
    unsigned int             next_ticket, counter;
};

inline std::string str_tolower(std::string str) {
    std::transform(str.begin(), str.end(), str.begin(), ::tolower);
    return str;
}

inline uint32_t str_to_uint32_t(const std::string &str) {
    char *end_ptr = nullptr;
    uint32_t result = (uint32_t) strtoul(str.c_str(), &end_ptr, 10);
    if (*end_ptr != '\0')
        throw std::runtime_error("Could not parse unsigned integer \"" + str + "\"");
    return result;
}

inline uint32_t str_to_int32_t(const std::string &str) {
    char *end_ptr = nullptr;
    int32_t result = (int32_t) strtol(str.c_str(), &end_ptr, 10);
    if (*end_ptr != '\0')
        throw std::runtime_error("Could not parse signed integer \"" + str + "\"");
    return result;
}

inline Float str_to_float(const std::string &str) {
    char *end_ptr = nullptr;
    Float result = (Float) strtod(str.c_str(), &end_ptr);
    if (*end_ptr != '\0')
        throw std::runtime_error("Could not parse floating point value \"" + str + "\"");
    return result;
}

inline std::vector<std::string> &str_tokenize(const std::string &s, char delim, std::vector<std::string> &elems, bool include_empty = false) {
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim))
        if (!item.empty() || include_empty)
            elems.push_back(item);
    return elems;
}

inline std::vector<std::string> str_tokenize(const std::string &s, char delim, bool include_empty) {
    std::vector<std::string> elems;
    str_tokenize(s, delim, elems, include_empty);
    return elems;
}

inline void jet(float x, float &r, float &g, float &b) {
    const Float rone = 0.8f, gone = 1.0f, bone = 1.0f;

    x = std::max(std::min(x, 1.f), 0.f);

    if (x < 1.f / 8.f) {
        r = 0;
        g = 0;
        b = bone * (.5f + x / (1.f / 8.f) * 0.5f);
    } else if (x < 3.f / 8.f) {
        r = 0;
        g = gone * (x - 1.f / 8.f) / (3.f / 8.f - 1.f / 8.f);
        b = bone;
    } else if (x < 5.f / 8.f) {
        r = rone * (x - 3.f / 8.f) / (5.f / 8.f - 3.f / 8.f);
        g = gone;
        b = (bone - (x - 3.f / 8.f) / (5.f / 8.f - 3.f / 8.f));
    } else if (x < 7.f / 8.f) {
        r = rone;
        g = (gone - (x - 5.f / 8.f) / (7.f / 8.f - 5.f / 8.f));
        b = 0;
    } else {
        r = (rone - (x - 7.f / 8.f) / (1.f - 7.f / 8.f) * .5f);
        g = 0;
        b = 0;
    }
}

inline void jet(VectorXf &X, MatrixXu8 &C, float min, float max) {
    for (int i = 0; i < X.size(); ++i) {
        float r, g, b;
        jet((-min + X[i]) / (max - min), r, g, b);
        C.col(i) <<
            (uint8_t) (r * 255.f),
            (uint8_t) (g * 255.f),
            (uint8_t) (b * 255.f),
            (uint8_t) 255;
    }
}

inline void jet(VectorXf &X, MatrixXu8 &C) {
    jet(X, C, X.minCoeff(), X.maxCoeff());
}


inline Vector3f hsv_to_rgb(Float h, Float s, Float v) {
    if (s == 0.f) { // achromatic (grey)
        return Vector3f::Constant(v);
    }
    h *= 6;
    int i = std::floor(h);
    Float f = h - i; // fractional part of h
    Float p = v * (1 - s);
    Float q = v * (1 - s * f);
    Float t = v * (1 - s * (1 - f));
    switch (i) {
        case 0:  return Vector3f(v, t, p); break;
        case 1:  return Vector3f(q, v, p); break;
        case 2:  return Vector3f(p, v, t); break;
        case 3:  return Vector3f(p, q, v); break;
        case 4:  return Vector3f(t, p, v); break;
        default: return Vector3f(v, p, q); break;
    }
}
