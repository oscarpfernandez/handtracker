#include "platform_tracker.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void printUsage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n\n"
              << "Options:\n"
              << "  --camera <index>           Camera device index (default: 0)\n"
              << "  --max-hands <count>        Maximum hands to track (default: 2)\n"
              << "  --palm-score <0..1>        Palm detector score threshold (default: 0.50)\n"
              << "  --min-confidence <0..1>    Hand presence confidence threshold (default: 0.50)\n"
              << "  --smoothing <0.05..1>      EMA smoothing factor; 1 disables (default: 0.45)\n"
              << "  --palm-model <path>        Path to palm_detection_mediapipe ONNX model\n"
              << "  --hand-model <path>        Path to handpose_estimation_mediapipe ONNX model\n"
              << "  --poses <path>             Path to saved poses file (default: poses.db)\n"
              << "  --pose-threshold <0.05..1> Max normalized joint distance to match (default: 0.28)\n"
              << "  --pose-rotation-invariant  Ignore in-plane hand rotation when matching poses\n"
              << "  --pose-exact-side          Do not match mirrored left/right pose equivalents\n"
              << "  --no-pose-list             Hide saved poses panel at startup\n"
              << "  --no-mirror                Disable horizontal mirroring\n"
              << "  --labels                   Show anatomical joint labels at startup\n"
              << "  --no-palm-arch             Hide knuckle bridge connections\n"
              << "  --no-hud                   Hide top-left HUD overlay\n"
              << "  -h, --help                 Show this help message\n\n"
              << "Runtime keys:\n"
              << "  Q / Esc   Quit\n"
              << "  N         Save current hand pose with a custom label/name\n"
              << "  X         Delete the most recently saved pose sample\n"
              << "  R         Reload saved poses from disk\n"
              << "  + / -     Loosen / tighten pose match threshold\n"
              << "  C         Toggle saved poses list panel\n"
              << "  L         Toggle joint labels\n"
              << "  M         Toggle horizontal mirror\n"
              << "  S         Toggle smoothing\n"
              << "  P         Toggle palm arch bridge\n"
              << "  H         Toggle HUD\n";
}

bool parseIntArg(int& i, int argc, char** argv, int& outValue) {
    if (i + 1 >= argc) {
        std::cerr << "Error: Missing value for " << argv[i] << "\n";
        return false;
    }
    char* end = nullptr;
    const long v = std::strtol(argv[++i], &end, 10);
    if (!end || *end != '\0') {
        std::cerr << "Error: Invalid integer value for " << argv[i - 1] << ": " << argv[i] << "\n";
        return false;
    }
    outValue = static_cast<int>(v);
    return true;
}

bool parseFloatArg(int& i, int argc, char** argv, float& outValue) {
    if (i + 1 >= argc) {
        std::cerr << "Error: Missing value for " << argv[i] << "\n";
        return false;
    }
    char* end = nullptr;
    const float v = std::strtof(argv[++i], &end);
    if (!end || *end != '\0') {
        std::cerr << "Error: Invalid float value for " << argv[i - 1] << ": " << argv[i] << "\n";
        return false;
    }
    outValue = v;
    return true;
}

bool parseStringArg(int& i, int argc, char** argv, std::string& outValue) {
    if (i + 1 >= argc) {
        std::cerr << "Error: Missing value for " << argv[i] << "\n";
        return false;
    }
    outValue = argv[++i];
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    handtracker::TrackerConfig config{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--camera") {
            if (!parseIntArg(i, argc, argv, config.cameraIndex) || config.cameraIndex < 0) {
                std::cerr << "Error: --camera must be >= 0\n";
                return 2;
            }
        } else if (arg == "--max-hands") {
            if (!parseIntArg(i, argc, argv, config.maxHands) || config.maxHands < 1) {
                std::cerr << "Error: --max-hands must be >= 1\n";
                return 2;
            }
        } else if (arg == "--palm-score") {
            if (!parseFloatArg(i, argc, argv, config.palmScoreThreshold) ||
                config.palmScoreThreshold < 0.0f || config.palmScoreThreshold > 1.0f) {
                std::cerr << "Error: --palm-score must be in [0, 1]\n";
                return 2;
            }
        } else if (arg == "--min-confidence") {
            if (!parseFloatArg(i, argc, argv, config.minConfidence) ||
                config.minConfidence < 0.0f || config.minConfidence > 1.0f) {
                std::cerr << "Error: --min-confidence must be in [0, 1]\n";
                return 2;
            }
        } else if (arg == "--smoothing") {
            if (!parseFloatArg(i, argc, argv, config.smoothingAlpha) ||
                config.smoothingAlpha < 0.05f || config.smoothingAlpha > 1.0f) {
                std::cerr << "Error: --smoothing must be in [0.05, 1]\n";
                return 2;
            }
        } else if (arg == "--palm-model") {
            if (!parseStringArg(i, argc, argv, config.palmModelPath)) {
                return 2;
            }
        } else if (arg == "--hand-model") {
            if (!parseStringArg(i, argc, argv, config.handPoseModelPath)) {
                return 2;
            }
        } else if (arg == "--poses") {
            if (!parseStringArg(i, argc, argv, config.posesPath)) {
                return 2;
            }
        } else if (arg == "--pose-threshold") {
            if (!parseFloatArg(i, argc, argv, config.poseMaxDistance) ||
                config.poseMaxDistance < 0.05f || config.poseMaxDistance > 1.5f) {
                std::cerr << "Error: --pose-threshold must be in [0.05, 1.5]\n";
                return 2;
            }
        } else if (arg == "--pose-rotation-invariant") {
            config.poseRotationInvariant = true;
        } else if (arg == "--pose-exact-side") {
            config.poseMirrorInvariant = false;
        } else if (arg == "--no-pose-list") {
            config.showPoseList = false;
        } else if (arg == "--no-mirror") {
            config.mirror = false;
        } else if (arg == "--labels") {
            config.showLabels = true;
        } else if (arg == "--no-palm-arch") {
            config.showPalmArch = false;
        } else if (arg == "--no-hud") {
            config.showHud = false;
        } else {
            std::cerr << "Error: Unknown option: " << arg << "\n";
            printUsage(argv[0]);
            return 2;
        }
    }

    return handtracker::runHandTracker(config);
}
