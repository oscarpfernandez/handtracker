#pragma once

#include <string>

namespace handtracker {

struct TrackerConfig {
    int maxHands = 2;
    int cameraIndex = 0;
    float minConfidence = 0.50f;
    float palmScoreThreshold = 0.50f;
    float smoothingAlpha = 0.45f;
    bool mirror = true;
    bool showLabels = false;
    bool showPalmArch = true;
    bool showHud = true;
    bool showPoseList = true;
    std::string palmModelPath = "models/palm_detection_mediapipe_2023feb.onnx";
    std::string handPoseModelPath = "models/handpose_estimation_mediapipe_2023feb.onnx";
    std::string posesPath = "poses.db";
    float poseMaxDistance = 0.28f;
    bool poseRotationInvariant = false;
    bool poseMirrorInvariant = true;
};

// Runs live camera capture, ONNX hand tracking, and OpenCV skeleton overlay window.
// Returns 0 on normal exit, non-zero on initialization or model-load error.
int runHandTracker(const TrackerConfig& config);

}  // namespace handtracker
