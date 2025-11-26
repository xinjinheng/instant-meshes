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
#include <string>
#include <sstream>
#include <fstream>
#include <cstdarg>
#include <ctime>
#include <type_traits>
#include <exception>
#include <utility>
#include <functional>
#include <csignal>
#include <stacktrace>
#include <optional>

#define PARALLELIZE
#define SINGLE_PRECISION
#define GRAIN_SIZE 1024

// Enable stack trace support
#if defined(__cpp_lib_stacktrace)
#define ENABLE_STACK_TRACE 1
#else
#define ENABLE_STACK_TRACE 0
#endif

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

// Exception classes
class NullPointerException : public std::runtime_error {
public:
    explicit NullPointerException(const std::string &msg) : std::runtime_error(msg) {}
};

class ResourceLoadException : public std::runtime_error {
public:
    explicit ResourceLoadException(const std::string &msg) : std::runtime_error(msg) {}
};

class NetworkException : public std::runtime_error {
public:
    explicit NetworkException(const std::string &msg) : std::runtime_error(msg) {}
};

class ParallelException : public std::runtime_error {
public:
    explicit ParallelException(const std::string &msg) : std::runtime_error(msg) {}
};

class MathException : public std::runtime_error {
public:
    explicit MathException(const std::string &msg) : std::runtime_error(msg) {}
};

class ArgumentException : public std::runtime_error {
public:
    explicit ArgumentException(const std::string &msg) : std::runtime_error(msg) {}
};

// SafePtr template class
/**
 * @brief A smart pointer that provides automatic null value checking and exception throwing
 * @tparam T Type of the pointed-to object
 */
template <typename T>
class SafePtr {
private:
    T* ptr;
    std::string name;

    void checkNull() const {
        if (ptr == nullptr) {
            throw NullPointerException(name.empty() ? "SafePtr is null" : "SafePtr '" + name + "' is null");
        }
    }

public:
    /**
     * @brief Default constructor
     */
    SafePtr() : ptr(nullptr), name("") {}

    /**
     * @brief Constructor with raw pointer
     * @param p Raw pointer to manage
     * @param n Optional name for better error messages
     */
    explicit SafePtr(T* p, const std::string &n = "") : ptr(p), name(n) {}

    /**
     * @brief Copy constructor
     */
    SafePtr(const SafePtr &other) : ptr(other.ptr), name(other.name) {}

    /**
     * @brief Move constructor
     */
    SafePtr(SafePtr &&other) noexcept : ptr(other.ptr), name(std::move(other.name)) {
        other.ptr = nullptr;
    }

    /**
     * @brief Destructor
     */
    ~SafePtr() = default;

    /**
     * @brief Copy assignment operator
     */
    SafePtr &operator=(const SafePtr &other) {
        if (this != &other) {
            ptr = other.ptr;
            name = other.name;
        }
        return *this;
    }

    /**
     * @brief Move assignment operator
     */
    SafePtr &operator=(SafePtr &&other) noexcept {
        if (this != &other) {
            ptr = other.ptr;
            name = std::move(other.name);
            other.ptr = nullptr;
        }
        return *this;
    }

    /**
     * @brief Assignment from raw pointer
     */
    SafePtr &operator=(T* p) {
        ptr = p;
        return *this;
    }

    /**
     * @brief Dereference operator
     */
    T &operator*() const {
        checkNull();
        return *ptr;
    }

    /**
     * @brief Member access operator
     */
    T* operator->() const {
        checkNull();
        return ptr;
    }

    /**
     * @brief Get the raw pointer (use with caution)
     */
    T* get() const {
        return ptr;
    }

    /**
     * @brief Check if the pointer is null
     */
    bool isNull() const {
        return ptr == nullptr;
    }

    /**
     * @brief Explicit conversion to bool
     */
    explicit operator bool() const {
        return !isNull();
    }

    /**
     * @brief Set a name for better error messages
     */
    void setName(const std::string &n) {
        name = n;
    }

    /**
     * @brief Reset the pointer
     */
    void reset(T* p = nullptr) {
        ptr = p;
    }
};

// Log class
/**
 * @brief Multi-level logging system with stack trace support for errors
 */
class Log {
public:
    enum Level {
        DEBUG,
        INFO,
        WARN,
        ERROR
    };

private:
    static Level currentLevel;
    static std::ofstream logFile;
    static std::mutex logMutex;
    static bool consoleOutput;
    static bool fileOutput;

    static std::string levelToString(Level level) {
        switch (level) {
            case DEBUG: return "DEBUG";
            case INFO:  return "INFO";
            case WARN:  return "WARN";
            case ERROR: return "ERROR";
            default:    return "UNKNOWN";
        }
    }

    static std::string getTimestamp() {
        auto now = std::chrono::system_clock::now();
        auto time_t_now = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
        
        std::stringstream ss;
        ss << std::put_time(std::localtime(&time_t_now), "%Y-%m-%d %H:%M:%S.") << std::setw(3) << std::setfill('0') << ms.count();
        return ss.str();
    }

    static std::string getStackTrace() {
        std::ostringstream oss;
        oss << std::this_thread::get_id() << "\n";
        
        try {
            std::stacktrace st = std::stacktrace::current();
            for (std::size_t i = 1; i < st.size(); ++i) {
                oss << "  " << st[i] << "\n";
            }
        } catch (...) {
            oss << "  Stack trace not available\n";
        }
        
        return oss.str();
    }

public:
    /**
     * @brief Initialize the logging system
     * @param level Minimum log level to output
     * @param filename Optional log file path
     * @param console Whether to output to console
     * @param file Whether to output to file
     */
    static void initialize(Level level = INFO, const std::string &filename = "", bool console = true, bool file = false) {
        currentLevel = level;
        consoleOutput = console;
        fileOutput = file;

        if (fileOutput && !filename.empty()) {
            logFile.open(filename, std::ios::app);
            if (!logFile.is_open()) {
                std::cerr << "Failed to open log file: " << filename << std::endl;
                fileOutput = false;
            }
        }
    }

    /**
     * @brief Shutdown the logging system
     */
    static void shutdown() {
        if (logFile.is_open()) {
            logFile.close();
        }
    }

    /**
     * @brief Set the current log level
     */
    static void setLevel(Level level) {
        currentLevel = level;
    }

    /**
     * @brief Log a message
     * @param level Log level
     * @param format Format string
     * @param ... Variable arguments
     */
    static void log(Level level, const char *format, ...) {
        if (level < currentLevel) {
            return;
        }

        std::lock_guard<std::mutex> lock(logMutex);

        va_list args;
        va_start(args, format);
        
        std::stringstream ss;
        ss << getTimestamp() << " [" << levelToString(level) << "] ";
        
        char buffer[4096];
        vsnprintf(buffer, sizeof(buffer), format, args);
        ss << buffer;
        
        va_end(args);

        if (level == ERROR) {
            ss << "\nStack trace:\n" << getStackTrace();
        }

        std::string message = ss.str();

        if (consoleOutput) {
            std::ostream &os = (level == ERROR) ? std::cerr : std::cout;
            os << message << std::endl;
        }

        if (fileOutput && logFile.is_open()) {
            logFile << message << std::endl;
        }
    }

    /**
     * @brief Log a debug message
     */
    static void debug(const char *format, ...) {
        if (DEBUG < currentLevel) {
            return;
        }

        va_list args;
        va_start(args, format);
        log(DEBUG, format, args);
        va_end(args);
    }

    /**
     * @brief Log an info message
     */
    static void info(const char *format, ...) {
        if (INFO < currentLevel) {
            return;
        }

        va_list args;
        va_start(args, format);
        log(INFO, format, args);
        va_end(args);
    }

    /**
     * @brief Log a warning message
     */
    static void warn(const char *format, ...) {
        if (WARN < currentLevel) {
            return;
        }

        va_list args;
        va_start(args, format);
        log(WARN, format, args);
        va_end(args);
    }

    /**
     * @brief Log an error message
     */
    static void error(const char *format, ...) {
        if (ERROR < currentLevel) {
            return;
        }

        va_list args;
        va_start(args, format);
        log(ERROR, format, args);
        va_end(args);
    }

    /**
     * @brief Log an exception
     */
    static void error(const std::exception &e) {
        error("Exception: %s", e.what());
    }

    /**
     * @brief Log an exception with custom message
     */
    static void error(const std::string &msg, const std::exception &e) {
        error("%s: %s", msg.c_str(), e.what());
    }
};

// Log class static members initialization
Log::Level Log::currentLevel = Log::INFO;
std::ofstream Log::logFile;
std::mutex Log::logMutex;
bool Log::consoleOutput = true;
bool Log::fileOutput = false;

// Memory allocation utilities
/**
 * @brief Allocate memory with error checking
 * @tparam T Type of object to allocate
 * @param count Number of objects to allocate
 * @param name Optional name for error messages
 * @return Pointer to allocated memory
 * @throws std::bad_alloc if allocation fails
 */
template <typename T>
T* safeMalloc(size_t count = 1, const std::string &name = "") {
    try {
        T* ptr = new T[count];
        Log::debug("Allocated %zu bytes for %s at address %p", sizeof(T) * count, name.empty() ? "unknown" : name.c_str(), ptr);
        return ptr;
    } catch (const std::bad_alloc &e) {
        Log::error("Memory allocation failed for %s: %s", name.empty() ? "unknown" : name.c_str(), e.what());
        throw;
    }
}

/**
 * @brief Free memory with error checking
 * @tparam T Type of object to free
 * @param ptr Pointer to memory to free
 * @param name Optional name for error messages
 */
template <typename T>
void safeFree(T* &ptr, const std::string &name = "") {
    if (ptr != nullptr) {
        Log::debug("Freeing memory for %s at address %p", name.empty() ? "unknown" : name.c_str(), ptr);
        delete[] ptr;
        ptr = nullptr;
    }
}

// Math utilities with safety checks
/**
 * @brief Safe division with zero check
 * @tparam T Numeric type
 * @param numerator Numerator
 * @param denominator Denominator
 * @return Result of division
 * @throws MathException if denominator is zero
 */
template <typename T>
T safeDivide(T numerator, T denominator, const std::string &context = "") {
    if (denominator == T(0)) {
        std::string msg = "Division by zero";
        if (!context.empty()) {
            msg += " in: " + context;
        }
        Log::error(msg.c_str());
        throw MathException(msg);
    }
    return numerator / denominator;
}

/**
 * @brief Safe square root with non-negative check
 * @tparam T Numeric type
 * @param value Value to take square root of
 * @return Square root of value
 * @throws MathException if value is negative
 */
template <typename T>
T safeSqrt(T value, const std::string &context = "") {
    if (value < T(0)) {
        std::string msg = "Square root of negative number";
        if (!context.empty()) {
            msg += " in: " + context;
        }
        Log::error(msg.c_str());
        throw MathException(msg);
    }
    return std::sqrt(value);
}

/**
 * @brief Check if a value is finite (not NaN or infinite)
 * @tparam T Numeric type
 * @param value Value to check
 * @param context Optional context for error message
 * @return True if value is finite
 * @throws MathException if value is not finite
 */
template <typename T>
bool checkFinite(T value, const std::string &context = "") {
    if (!std::isfinite(value)) {
        std::string msg = "Non-finite value detected";
        if (!context.empty()) {
            msg += " in: " + context;
        }
        Log::error(msg.c_str());
        throw MathException(msg);
    }
    return true;
}

// Parallel task wrapper with exception handling
/**
 * @brief Wrapper for TBB tasks that catches and logs exceptions
 * @tparam Func Task function type
 */
template <typename Func>
class ParallelTaskWrapper {
private:
    Func func;
    std::string taskName;

public:
    /**
     * @brief Constructor
     * @param f Task function
     * @param name Task name for logging
     */
    ParallelTaskWrapper(Func f, const std::string &name = "") : func(std::move(f)), taskName(name) {}

    /**
     * @brief Operator() for TBB execution
     */
    void operator()() const {
        try {
            Log::debug("Starting parallel task: %s", taskName.empty() ? "unknown" : taskName.c_str());
            func();
            Log::debug("Completed parallel task: %s", taskName.empty() ? "unknown" : taskName.c_str());
        } catch (const std::exception &e) {
            Log::error("Exception in parallel task %s: %s", taskName.empty() ? "unknown" : taskName.c_str(), e.what());
            // Re-throw to allow TBB to handle it
            throw;
        } catch (...) {
            Log::error("Unknown exception in parallel task %s", taskName.empty() ? "unknown" : taskName.c_str());
            // Re-throw to allow TBB to handle it
            throw;
        }
    }

    /**
     * @brief Create a wrapper for a task function
     * @tparam F Task function type
     * @param f Task function
     * @param name Task name for logging
     * @return Wrapped task
     */
    template <typename F>
    static ParallelTaskWrapper<F> create(F f, const std::string &name = "") {
        return ParallelTaskWrapper<F>(std::move(f), name);
    }
};

// State snapshot utility
/**
 * @brief Utility class for creating and managing program state snapshots
 */
class StateSnapshot {
private:
    std::string snapshotName;
    std::string timestamp;
    std::function<void()> restoreFunction;

public:
    /**
     * @brief Constructor
     * @param name Snapshot name
     * @param restoreFunc Function to restore the state
     */
    StateSnapshot(const std::string &name, std::function<void()> restoreFunc)
        : snapshotName(name), restoreFunction(std::move(restoreFunc)) {
        auto now = std::chrono::system_clock::now();
        auto time_t_now = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&time_t_now), "%Y-%m-%d %H:%M:%S");
        timestamp = ss.str();
        
        Log::info("Created state snapshot: %s at %s", snapshotName.c_str(), timestamp.c_str());
    }

    /**
     * @brief Restore the state from this snapshot
     */
    void restore() {
        Log::info("Restoring state from snapshot: %s", snapshotName.c_str());
        try {
            restoreFunction();
            Log::info("Successfully restored state from snapshot: %s", snapshotName.c_str());
        } catch (const std::exception &e) {
            Log::error("Failed to restore state from snapshot %s: %s", snapshotName.c_str(), e.what());
            throw;
        }
    }

    /**
     * @brief Get the snapshot name
     */
    const std::string &getName() const {
        return snapshotName;
    }

    /**
     * @brief Get the snapshot timestamp
     */
    const std::string &getTimestamp() const {
        return timestamp;
    }
};

// Global state for snapshots
inline std::vector<std::shared_ptr<StateSnapshot>> g_snapshots;
inline std::mutex g_snapshotsMutex;

/**
 * @brief Create a new state snapshot
 * @param name Snapshot name
 * @param restoreFunc Function to restore the state
 * @return Shared pointer to the new snapshot
 */
inline std::shared_ptr<StateSnapshot> createSnapshot(const std::string &name, std::function<void()> restoreFunc) {
    std::lock_guard<std::mutex> lock(g_snapshotsMutex);
    auto snapshot = std::make_shared<StateSnapshot>(name, std::move(restoreFunc));
    g_snapshots.push_back(snapshot);
    return snapshot;
}

/**
 * @brief Get the most recent state snapshot
 * @return Shared pointer to the most recent snapshot, or null if none exist
 */
inline std::shared_ptr<StateSnapshot> getMostRecentSnapshot() {
    std::lock_guard<std::mutex> lock(g_snapshotsMutex);
    if (g_snapshots.empty()) {
        return nullptr;
    }
    return g_snapshots.back();
}

/**
 * @brief Clear all state snapshots
 */
inline void clearSnapshots() {
    std::lock_guard<std::mutex> lock(g_snapshotsMutex);
    g_snapshots.clear();
    Log::info("Cleared all state snapshots");
}

// Global exception handler
inline void globalExceptionHandler() {
    try {
        throw;
    } catch (const std::exception &e) {
        Log::error("Unhandled exception: %s", e.what());
    } catch (...) {
        Log::error("Unhandled unknown exception");
    }
    
    // Try to restore to most recent snapshot
    auto snapshot = getMostRecentSnapshot();
    if (snapshot) {
        Log::info("Attempting to restore to most recent snapshot");
        try {
            snapshot->restore();
        } catch (...) {
            Log::error("Failed to restore from snapshot");
        }
    }
}
