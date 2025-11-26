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
#include "common.h"
#include <thread>
#include <cstdlib>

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
                    Log::error("main", "Missing thread count argument");
                    help = true;
                    continue;
                }
                nprocs = str_to_uint32_t(argv[i]);
                if (nprocs < 1 || nprocs > std::thread::hardware_concurrency() * 2) {
                    Log::warn("main", "Thread count %u is outside recommended range (1-%u)", 
                             nprocs, std::thread::hardware_concurrency() * 2);
                }
            } else if (strcmp("--smooth", argv[i]) == 0 || strcmp("-S", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing smoothing iteration count argument");
                    help = true;
                    continue;
                }
                smooth_iter = str_to_uint32_t(argv[i]);
                if (smooth_iter < 0 || smooth_iter > 10) {
                    Log::warn("main", "Smoothing iterations %u is outside recommended range (0-10)", smooth_iter);
                }
            } else if (strcmp("--knn", argv[i]) == 0 || strcmp("-k", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing knn point count argument");
                    help = true;
                    continue;
                }
                knn_points = str_to_uint32_t(argv[i]);
                if (knn_points < 3 || knn_points > 100) {
                    Log::warn("main", "kNN points %u is outside recommended range (3-100)", knn_points);
                }
            } else if (strcmp("--crease", argv[i]) == 0 || strcmp("-c", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing crease angle argument");
                    help = true;
                    continue;
                }
                crease_angle = str_to_float(argv[i]);
                if (crease_angle < 0 || crease_angle > 180) {
                    Log::warn("main", "Crease angle %.1f is outside valid range (0-180 degrees)", crease_angle);
                }
            } else if (strcmp("--rosy", argv[i]) == 0 || strcmp("-r", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing rotation symmetry type");
                    help = true;
                    continue;
                }
                rosy = str_to_int32_t(argv[i]);
                if (rosy != 2 && rosy != 4 && rosy != 6) {
                    Log::error("main", "Invalid rotation symmetry type %d (must be 2, 4, or 6)", rosy);
                    help = true;
                }
            } else if (strcmp("--posy", argv[i]) == 0 || strcmp("-p", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing position symmetry type");
                    help = true;
                    continue;
                }
                posy = str_to_int32_t(argv[i]);
                if (posy == 6)
                    posy = 3;
                if (posy != 3 && posy != 4) {
                    Log::error("main", "Invalid position symmetry type %d (must be 4 or 6)", posy);
                    help = true;
                }
            } else if (strcmp("--scale", argv[i]) == 0 || strcmp("-s", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing scale argument");
                    help = true;
                    continue;
                }
                scale = str_to_float(argv[i]);
                if (scale <= 0) {
                    Log::error("main", "Scale must be a positive value (got %.3f)", scale);
                    help = true;
                }
            } else if (strcmp("--faces", argv[i]) == 0 || strcmp("-f", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing face count argument");
                    help = true;
                    continue;
                }
                face_count = str_to_int32_t(argv[i]);
                if (face_count <= 0) {
                    Log::error("main", "Face count must be a positive integer (got %d)", face_count);
                    help = true;
                }
            } else if (strcmp("--vertices", argv[i]) == 0 || strcmp("-v", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing vertex count argument");
                    help = true;
                    continue;
                }
                vertex_count = str_to_int32_t(argv[i]);
                if (vertex_count <= 0) {
                    Log::error("main", "Vertex count must be a positive integer (got %d)", vertex_count);
                    help = true;
                }
            } else if (strcmp("--output", argv[i]) == 0 || strcmp("-o", argv[i]) == 0) {
                if (++i >= argc) {
                    Log::error("main", "Missing batch mode output file argument");
                    help = true;
                    continue;
                }
                batchOutput = argv[i];
                if (batchOutput.empty()) {
                    Log::error("main", "Output file path cannot be empty");
                    help = true;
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
                    Log::error("main", "Invalid argument: \"%s\"", argv[i]);
                    help = true;
                } else {
                    args.push_back(argv[i]);
                }
            }
        }
    } catch (const std::exception &e) {
        Log::error("main", "Error parsing command line arguments: %s", e.what());
        help = true;
    }

    if ((posy != 3 && posy != 4) || (rosy != 2 && rosy != 4 && rosy != 6)) {
        Log::error("main", "Invalid symmetry type: rosy=%d, posy=%d (must be rosy=2/4/6, posy=4/6)", rosy, posy);
        help  = true;
    }

    int nConstraints = 0;
    nConstraints += scale > 0 ? 1 : 0;
    nConstraints += face_count > 0 ? 1 : 0;
    nConstraints += vertex_count > 0 ? 1 : 0;

    if (nConstraints > 1) {
        Log::error("main", "Only one of the --scale, --face and --vertices parameters can be used at once");
        help = true;
    }

    if (args.size() > 1 || help || (!batchOutput.empty() && args.size() == 0)) {
        cout << "Syntax: " << argv[0] << " [options] <input mesh / point cloud / application state snapshot>" << endl;
        cout << "Options:" << endl;
        cout << "   -o, --output <output>     Writes to the specified PLY/OBJ output file in batch mode" << endl;
        cout << "   -t, --threads <count>     Number of threads used for parallel computations" << endl;
        cout << "   -d, --deterministic       Prefer (slower) deterministic algorithms" << endl;
        cout << "   -c, --crease <degrees>    Dihedral angle threshold for creases (0-180)" << endl;
        cout << "   -S, --smooth <iter>       Number of smoothing & ray tracing reprojection steps (0-10, default: 2)" << endl;
        cout << "   -D, --dominant            Generate a tri/quad dominant mesh instead of a pure tri/quad mesh" << endl;
        cout << "   -i, --intrinsic           Intrinsic mode (extrinsic is the default)" << endl;
        cout << "   -b, --boundaries          Align to boundaries (only applies when the mesh is not closed)" << endl;
        cout << "   -r, --rosy <number>       Specifies the orientation symmetry type (2, 4, or 6)" << endl;
        cout << "   -p, --posy <number>       Specifies the position symmetry type (4 or 6)" << endl;
        cout << "   -s, --scale <scale>       Desired world space length of edges in the output (positive value)" << endl;
        cout << "   -f, --faces <count>       Desired face count of the output mesh (positive integer)" << endl;
        cout << "   -v, --vertices <count>    Desired vertex count of the output mesh (positive integer)" << endl;
        cout << "   -C, --compat              Compatibility mode to load snapshots from old software versions" << endl;
        cout << "   -k, --knn <count>         Point cloud mode: number of adjacent points to consider (3-100)" << endl;
        cout << "   -F, --fullscreen          Open a full-screen window" << endl;
        cout << "   -h, --help                Display this message" << endl;
        return -1;
    }

    if (args.size() == 0)
        Log::info("main", "Running in GUI mode, start with -h for instructions on batch mode.");

    // 初始化线程池并添加状态监控
    tbb::task_scheduler_init init(nprocs == -1 ? tbb::task_scheduler_init::automatic : nprocs);
    Log::info("main", "Initialized TBB task scheduler with %d threads", 
             init.max_threads());

    if (!batchOutput.empty() && args.size() == 1) {
        try {
            Log::info("main", "Starting batch processing: input=%s, output=%s", args[0].c_str(), batchOutput.c_str());
            batch_process(args[0], batchOutput, rosy, posy, scale, face_count,
                          vertex_count, crease_angle, extrinsic,
                          align_to_boundaries, smooth_iter, knn_points,
                          !dominant, deterministic);
            Log::info("main", "Batch processing completed successfully");
            return 0;
        } catch (const NullPointerException &e) {
            Log::error("main", "Null pointer exception during batch processing: %s", e.what());
            return -1;
        } catch (const ResourceLoadException &e) {
            Log::error("main", "Resource load exception during batch processing: %s", e.what());
            return -1;
        } catch (const std::exception &e) {
            Log::error("main", "Runtime error during batch processing: %s", e.what());
            return -1;
        } catch (...) {
            Log::error("main", "Unknown error during batch processing");
            return -1;
        }
    }

    try {
        Log::info("main", "Initializing NanoGUI");
        nanogui::init();

        #if defined(__APPLE__)
            if (launched_from_finder)
                nanogui::chdir_to_bundle_parent();
        #endif

        {
            nanogui::ref<Viewer> viewer = new Viewer(fullscreen, deterministic);
            viewer->setVisible(true);

            if (args.size() == 1) {
                Log::info("main", "Loading input file: %s", args[0].c_str());
                if (Serializer::isSerializedFile(args[0])) {
                    viewer->loadState(args[0], compat);
                } else {
                    viewer->loadInput(args[0], crease_angle,
                            scale, face_count, vertex_count,
                            rosy, posy, knn_points);
                    viewer->setExtrinsic(extrinsic);
                }
            }

            Log::info("main", "Starting NanoGUI main loop");
            nanogui::mainloop();
        }

        nanogui::shutdown();
        Log::info("main", "Application exited successfully");
    } catch (const NullPointerException &e) {
        std::string error_msg = std::string("Null pointer exception: ") + std::string(e.what());
        Log::error("main", error_msg.c_str());
        #if defined(_WIN32)
            MessageBoxA(nullptr, error_msg.c_str(), "Fatal Error", MB_ICONERROR | MB_OK);
        #else
            std::cerr << error_msg << endl;
        #endif
        return -1;
    } catch (const ResourceLoadException &e) {
        std::string error_msg = std::string("Resource load error: ") + std::string(e.what());
        Log::error("main", error_msg.c_str());
        #if defined(_WIN32)
            MessageBoxA(nullptr, error_msg.c_str(), "Error", MB_ICONERROR | MB_OK);
        #else
            std::cerr << error_msg << endl;
        #endif
        return -1;
    } catch (const std::runtime_error &e) {
        std::string error_msg = std::string("Runtime error: ") + std::string(e.what());
        Log::error("main", error_msg.c_str());
        #if defined(_WIN32)
            MessageBoxA(nullptr, error_msg.c_str(), "Fatal Error", MB_ICONERROR | MB_OK);
        #else
            std::cerr << error_msg << endl;
        #endif
        return -1;
    } catch (...) {
        std::string error_msg = "Unknown fatal error occurred";
        Log::error("main", error_msg.c_str());
        #if defined(_WIN32)
            MessageBoxA(nullptr, error_msg.c_str(), "Fatal Error", MB_ICONERROR | MB_OK);
        #else
            std::cerr << error_msg << endl;
        #endif
        return -1;
    }

    return EXIT_SUCCESS;
}
