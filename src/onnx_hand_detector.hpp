#pragma once

#include "hand_skeleton.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace handtracker {

struct PalmDetection {
    cv::Rect2f bbox;                          // [x, y, w, h] in image pixel coords
    std::array<cv::Point2f, 7> landmarks{};   // 7 palm keypoints in image pixel coords
    float score = 0.0f;
};

// MediaPipe palm detection model (192x192 NHWC float32 [0,1] RGB) via ONNX Runtime.
class PalmDetector {
public:
    PalmDetector(const std::string& modelPath,
                 float scoreThreshold = 0.50f,
                 float nmsThreshold = 0.30f,
                 int topK = 500);
    ~PalmDetector();

    PalmDetector(const PalmDetector&) = delete;
    PalmDetector& operator=(const PalmDetector&) = delete;
    PalmDetector(PalmDetector&&) noexcept;
    PalmDetector& operator=(PalmDetector&&) noexcept;

    std::vector<PalmDetection> detect(const cv::Mat& bgrFrame) const;

    const std::string& inputName() const;
    const std::vector<std::string>& outputNames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// MediaPipe 21-joint hand pose estimator (224x224 NHWC float32 [0,1] RGB) via ONNX Runtime.
class HandPoseEstimator {
public:
    HandPoseEstimator(const std::string& modelPath, float confThreshold = 0.50f);
    ~HandPoseEstimator();

    HandPoseEstimator(const HandPoseEstimator&) = delete;
    HandPoseEstimator& operator=(const HandPoseEstimator&) = delete;
    HandPoseEstimator(HandPoseEstimator&&) noexcept;
    HandPoseEstimator& operator=(HandPoseEstimator&&) noexcept;

    // Estimates a normalized [0, 1] top-left HandSkeleton from a detected palm.
    // Returns false when confidence is below threshold or crop is invalid.
    bool estimate(const cv::Mat& bgrFrame,
                  const PalmDetection& palm,
                  HandSkeleton& outHand) const;

    const std::string& inputName() const;
    const std::vector<std::string>& outputNames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Exposed for unit testing: generates the 2016 MediaPipe palm anchors (24x24x2 + 12x12x6).
std::vector<cv::Point2f> generatePalmAnchors();

}  // namespace handtracker
