/*
    main.cpp -- Instant Meshes application entry point

    This file is part of the implementation of

        Instant Field-Aligned Meshes
        Wenzel Jakob, Daniele Panozzo, Marco Tarini, and Olga Sorkine-Hornung
        In ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2015)

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "batch.h"
#include "viewer.h"
#include "serializer.h"
#include <thread>
#include <cstdlib>
#include <future>
#include <chrono>

/* Force usage of discrete GPU on laptops */
NANOGUI_FORCE_DISCRETE_GPU();

int nprocs = -1;

int main(int argc, char **argv) {
    std::vector<std::string> args;
    bool extrinsic = true, dominant = false, align_to_boundaries = false;
    bool fullscreen = false, help = false, deterministic = false, compat = false;
    int rosy = 4, posy = 4, face_count = -1, vertex_count = -1;
    uint32_t knn_points = 10, smooth_iter = 2;
    Float crease_angle = -1, scale = -1;
    std::string batchOutput;
    #if defined(__APPLE__)
        bool launched_from_finder = false;
    #endif

    try {
        for (int i=1; i<argc; ++i) {
            // 严格校验：检查参数是否以'-'开头但未被识别
            if (strncmp(argv[i], "-", 1) == 0 && strcmp(argv[i], "-psn") != 0) {
                bool valid_arg = false;
                // 列出所有合法的参数选项
                const char* valid_args[] = {"--fullscreen", "-F", "--help", "-h", "--deterministic", "-d", "--intrinsic", "-i", "--boundaries", "-b", "--threads", "-t", "--smooth", "-S", "--knn", "-k", "--crease", "-c", "--rosy", "-r", "--posy", "-p", "--scale", "-s", "--faces", "-f", "--vertices", "-v", "--output", "-o", "--dominant", "-D", "--compat", "-C"};
                for (const char* valid : valid_args) {
                    if (strcmp(argv[i], valid) == 0) {
                        valid_arg = true;
                        break;
                    }
                }
                if (!valid_arg) {
                    cerr << "Invalid argument: \"" << argv[i] << "\"!" << endl;
                    help = true;
                    continue;
                }
            }
            if (strcmp("--fullscreen", argv[i]) == 0 || strcmp("-F", argv[i]) == 0) {
                fullscreen = true;
            } else if (strcmp("--help", argv[i]) == 0 || strcmp("-h", argv[i]) == 0) {
                help = true;
            } else if (strcmp("--deterministic", argv[i]) == 0 || strcmp("-d", argv[i]) == 0) {
                deterministic = true;
            } else if (strcmp("--intrinsic", argv[i]) == 0 || strcmp("-i", argv[i]) == 0) {
                extrinsic = false;
            } else if (strcmp("--boundaries", argv[i]) == 0 || strcmp("-b", argv[i]) == 0) {
                align_to_boundaries = true;
            } else if (strcmp("--threads", argv[i]) == 0 || strcmp("-t", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing thread count!" << endl;
                    return -1;
                }
                nprocs = str_to_uint32_t(argv[i]);
                // 严格校验：线程数必须大于0且小于等于硬件支持的最大线程数
                int max_threads = std::thread::hardware_concurrency();
                if (nprocs <= 0 || (max_threads > 0 && nprocs > max_threads)) {
                    cerr << "Invalid thread count: " << nprocs << "! Must be between 1 and " << max_threads << endl;
                    return -1;
                }
            } else if (strcmp("--smooth", argv[i]) == 0 || strcmp("-S", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing smoothing iteration count argument!" << endl;
                    return -1;
                }
                smooth_iter = str_to_uint32_t(argv[i]);
                // 严格校验：平滑迭代次数必须大于等于0
                if (smooth_iter > 100) {
                    cerr << "Invalid smoothing iteration count: " << smooth_iter << "! Must be between 0 and 100" << endl;
                    return -1;
                }
            } else if (strcmp("--knn", argv[i]) == 0 || strcmp("-k", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing knn point count argument!" << endl;
                    return -1;
                }
                knn_points = str_to_uint32_t(argv[i]);
                // 严格校验：KNN点数必须在1到100之间
                if (knn_points < 1 || knn_points > 100) {
                    cerr << "Invalid knn point count: " << knn_points << "! Must be between 1 and 100" << endl;
                    return -1;
                }
            } else if (strcmp("--crease", argv[i]) == 0 || strcmp("-c", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing crease angle argument!" << endl;
                    return -1;
                }
                crease_angle = str_to_float(argv[i]);
                // 严格校验：折痕角度必须在0到180度之间
                if (crease_angle < 0 || crease_angle > 180) {
                    cerr << "Invalid crease angle: " << crease_angle << "! Must be between 0 and 180 degrees" << endl;
                    return -1;
                }
            } else if (strcmp("--rosy", argv[i]) == 0 || strcmp("-r", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing rotation symmetry type!" << endl;
                    return -1;
                }
                rosy = str_to_int32_t(argv[i]);
                // 严格校验：旋转对称性类型必须是2、4或6
                if (rosy != 2 && rosy != 4 && rosy != 6) {
                    cerr << "Invalid rotation symmetry type: " << rosy << "! Must be 2, 4, or 6" << endl;
                    return -1;
                }
            } else if (strcmp("--posy", argv[i]) == 0 || strcmp("-p", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing position symmetry type!" << endl;
                    return -1;
                }
                posy = str_to_int32_t(argv[i]);
                // 严格校验：位置对称性类型必须是1、3或4
                if (posy != 1 && posy != 3 && posy != 4 && posy != 6) {
                    cerr << "Invalid position symmetry type: " << posy << "! Must be 1, 3, or 4" << endl;
                    return -1;
                }
                if (posy == 6)
                    posy = 3;
            } else if (strcmp("--scale", argv[i]) == 0 || strcmp("-s", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing scale argument!" << endl;
                    return -1;
                }
                scale = str_to_float(argv[i]);
                // 严格校验：缩放因子必须大于0
                if (scale <= 0) {
                    cerr << "Invalid scale argument: " << scale << "! Must be greater than 0" << endl;
                    return -1;
                }
            } else if (strcmp("--faces", argv[i]) == 0 || strcmp("-f", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing face count argument!" << endl;
                    return -1;
                }
                face_count = str_to_int32_t(argv[i]);
                // 严格校验：面数必须大于0
                if (face_count <= 0) {
                    cerr << "Invalid face count: " << face_count << "! Must be greater than 0" << endl;
                    return -1;
                }
            } else if (strcmp("--vertices", argv[i]) == 0 || strcmp("-v", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing vertex count argument!" << endl;
                    return -1;
                }
                vertex_count = str_to_int32_t(argv[i]);
                // 严格校验：顶点数必须大于0
                if (vertex_count <= 0) {
                    cerr << "Invalid vertex count: " << vertex_count << "! Must be greater than 0" << endl;
                    return -1;
                }
            } else if (strcmp("--output", argv[i]) == 0 || strcmp("-o", argv[i]) == 0) {
                if (++i >= argc) {
                    cerr << "Missing output path argument!" << endl;
                    return -1;
                }
                batchOutput = argv[i];
                // 严格校验：输出路径必须有效
                try {
                    std::filesystem::path output_path(batchOutput);
                    // 检查父目录是否存在
                    if (!output_path.parent_path().empty() && !std::filesystem::exists(output_path.parent_path())) {
                        cerr << "Output directory does not exist: " << output_path.parent_path() << endl;
                        return -1;
                    }
                } catch (const std::exception& e) {
                    cerr << "Invalid output path: " << e.what() << endl;
                    return -1;
                }
            } else if (strcmp("--dominant", argv[i]) == 0 || strcmp("-D", argv[i]) == 0) {
                dominant = true;
            } else if (strcmp("--compat", argv[i]) == 0 || strcmp("-C", argv[i]) == 0) {
                compat = true;
#if defined(__APPLE__)
            } else if (strncmp("-psn", argv[i], 4) == 0) {
                launched_from_finder = true;
#endif
            } else {
                if (strncmp(argv[i], "-", 1) == 0) {
                    cerr << "Invalid argument: \"" << argv[i] << "\"!" << endl;
                    help = true;
                } else {
                    // 严格校验：输入文件必须存在且可读
                    try {
                        std::filesystem::path input_path(argv[i]);
                        if (!std::filesystem::exists(input_path)) {
                            cerr << "Input file does not exist: " << input_path << endl;
                            return -1;
                        }
                        if (!std::filesystem::is_regular_file(input_path)) {
                            cerr << "Input is not a regular file: " << input_path << endl;
                            return -1;
                        }
                        // 检查文件可读性
                        std::ifstream file(input_path);
                        if (!file.is_open()) {
                            cerr << "Cannot open input file: " << input_path << endl;
                            return -1;
                        }
                        file.close();
                    } catch (const std::exception& e) {
                        cerr << "Invalid input file: " << e.what() << endl;
                        return -1;
                    }
                }
                args.push_back(argv[i]);
            }
        }
    } catch (const std::exception &e) {
        cerr << "Error parsing command line arguments: " << e.what() << endl;
        return -1;
    }
    
    // 严格校验：不能同时指定面数和顶点数
    if (face_count > 0 && vertex_count > 0) {
        cerr << "Cannot specify both face count and vertex count!" << endl;
        return -1;
    }

    if ((posy != 3 && posy != 4) || (rosy != 2 && rosy != 4 && rosy != 6)) {
        cerr << "Error: Invalid symmetry type!" << endl;
        help  = true;
    }

    int nConstraints = 0;
    nConstraints += scale > 0 ? 1 : 0;
    nConstraints += face_count > 0 ? 1 : 0;
    nConstraints += vertex_count > 0 ? 1 : 0;

    if (nConstraints > 1) {
        cerr << "Error: Only one of the --scale, --face and --vertices parameters can be used at once!" << endl;
        help = true;
    }

    // 严格校验：如果是批处理模式，必须指定输出路径
    if (!args.empty() && batchOutput.empty()) {
        cerr << "Batch mode requires an output path! Use --output or -o to specify." << endl;
        help = true;
    }
    
    if (args.size() > 1 || help || (!batchOutput.empty() && args.size() == 0)) {
        cout << "Syntax: " << argv[0] << " [options] <input mesh / point cloud / application state snapshot>" << endl;
        cout << endl;
        cout << "General options:" << endl;
        cout << "  --help, -h          Print this help text and exit" << endl;
        cout << "  --fullscreen, -F    Start in fullscreen mode" << endl;
        cout << "  --deterministic, -d Enable deterministic execution" << endl;
        cout << "  --compat, -C        Enable legacy OBJ export mode (with quad split)" << endl;
        cout << endl;
        cout << "Remeshing options:" << endl;
        cout << "  --intrinsic, -i     Intrinsic mode (input is a triangle mesh)" << endl;
        cout << "  --boundaries, -b    Align field to boundaries (intrinsic mode only)" << endl;
        cout << "  --crease, -c <val>  Crease angle (0-180 degrees, default: disabled)" << endl;
        cout << "  --rosy, -r <int>    Rotation symmetry (2, 4, or 6, default: 4)" << endl;
        cout << "  --posy, -p <int>    Position symmetry (1, 3, or 4, default: 4)" << endl;
        cout << "  --scale, -s <val>   Approximate edge length (must be > 0)" << endl;
        cout << "  --faces, -f <int>   Target face count (must be > 0)" << endl;
        cout << "  --vertices, -v <int> Target vertex count (must be > 0)" << endl;
        cout << endl;
        cout << "Point cloud options:" << endl;
        cout << "  --knn, -k <int>     Number of nearest neighbors (1-100, default: 10)" << endl;
        cout << "  --smooth, -S <int>  Smoothing iterations (0-100, default: 2)" << endl;
        cout << endl;
        cout << "Batch processing options:" << endl;
        cout << "  --output, -o <file> Output file path (batch mode, required)" << endl;
        cout << "  --threads, -t <int> Number of threads to use (1-" << std::thread::hardware_concurrency() << ", default: auto)" << endl;
        return -1;
    }

    if (args.size() == 0)
        cout << "Running in GUI mode, start with -h for instructions on batch mode." << endl;

    // 线程健康检查机制
    auto thread_health_check = [](std::future<void>& future, const std::string& task_name) {
        const auto timeout = std::chrono::minutes(5); // 5分钟超时
        if (future.wait_for(timeout) == std::future_status::timeout) {
            cerr << "Task '" << task_name << "' timed out after " << (int)timeout.count() / 60 << " minutes" << endl;
            throw std::runtime_error("Task timeout");
        }
    };

    try {
        if (!batchOutput.empty() && args.size() == 1) {
            if (nprocs == -1)
                nprocs = std::thread::hardware_concurrency();

            cerr << "Starting batch processing with " << nprocs << " threads" << endl;

            // 为批处理添加健康检查
            std::future<void> batch_future = std::async(std::launch::async, [&]() {
                tbb::task_scheduler_init init(nprocs == -1 ? tbb::task_scheduler_init::automatic : nprocs);
                batch_process(args[0], batchOutput, rosy, posy, scale, face_count,
                              vertex_count, crease_angle, extrinsic,
                              align_to_boundaries, smooth_iter, knn_points,
                              !dominant, deterministic);
            });

            try {
                thread_health_check(batch_future, "Batch processing");
            } catch (const std::exception& e) {
                cerr << "Batch processing error: " << e.what() << endl;
                throw;
            }

            cerr << "Batch processing completed successfully" << endl;
            return 0;
        } else {
            // 为GUI主循环添加健康检查
            std::future<void> gui_future = std::async(std::launch::async, [&]() {
                try {
                    nanogui::init();

                    #if defined(__APPLE__)
                        if (launched_from_finder)
                            nanogui::chdir_to_bundle_parent();
                    #endif

                    {
                        nanogui::ref<Viewer> viewer = new Viewer(fullscreen, deterministic);
                        viewer->setVisible(true);

                        if (args.size() == 1) {
                            if (Serializer::isSerializedFile(args[0])) {
                                viewer->loadState(args[0], compat);
                            } else {
                                viewer->loadInput(args[0], crease_angle,
                                        scale, face_count, vertex_count,
                                        rosy, posy, knn_points);
                                viewer->setExtrinsic(extrinsic);
                            }
                        }

                        nanogui::mainloop();
                    }

                    nanogui::shutdown();
                } catch (const std::runtime_error &e) {
                    std::string error_msg = std::string("Caught a fatal error: ") + std::string(e.what());
                    #if defined(_WIN32)
                        MessageBoxA(nullptr, error_msg.c_str(), NULL, MB_ICONERROR | MB_OK);
                    #else
                        std::cerr << error_msg << endl;
                    #endif
                    throw;
                }
            });

            try {
                thread_health_check(gui_future, "GUI main loop");
            } catch (const std::exception& e) {
                cerr << "GUI main loop error: " << e.what() << endl;
                throw;
            }
        }
    } catch (const std::exception& e) {
        cerr << "Application error: " << e.what() << endl;
        return -1;
    }

    return EXIT_SUCCESS;
}
