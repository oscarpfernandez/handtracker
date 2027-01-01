#include "onnx_hand_detector.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace handtracker {

namespace {

constexpr int kPalmInputSize = 192;
constexpr int kHandInputSize = 224;
constexpr double kPi = 3.14159265358979323846;

Ort::Env& sharedOrtEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "handtracker");
    return env;
}

Ort::SessionOptions makeSessionOptions() {
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetIntraOpNumThreads(2);
    return opts;
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

struct CropResult {
    cv::Mat image;
    cv::Rect2f clippedBox;  // [x, y, w, h] in source image coords
    cv::Point2f bias;       // top-left of padded square in source image coords
    bool valid = false;
};

CropResult cropAndPadFromBox(const cv::Mat& src,
                             const cv::Rect2f& box,
                             float shiftY,
                             float enlargeScale,
                             bool forRotation) {
    CropResult res{};
    if (src.empty() || box.width <= 1.0f || box.height <= 1.0f) {
        return res;
    }

    const float shiftedY1 = box.y + shiftY * box.height;
    const float shiftedY2 = (box.y + box.height) + shiftY * box.height;
    const float cx = box.x + box.width * 0.5f;
    const float cy = (shiftedY1 + shiftedY2) * 0.5f;
    const float halfW = box.width * enlargeScale * 0.5f;
    const float halfH = box.height * enlargeScale * 0.5f;

    const int x1 = std::clamp(static_cast<int>(cx - halfW), 0, src.cols);
    const int y1 = std::clamp(static_cast<int>(cy - halfH), 0, src.rows);
    const int x2 = std::clamp(static_cast<int>(cx + halfW), 0, src.cols);
    const int y2 = std::clamp(static_cast<int>(cy + halfH), 0, src.rows);

    if (x2 <= x1 || y2 <= y1) {
        return res;
    }

    cv::Mat cropped = src(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    const int sideLen = forRotation
        ? static_cast<int>(std::hypot(static_cast<double>(cropped.rows),
                                      static_cast<double>(cropped.cols)))
        : std::max(cropped.rows, cropped.cols);

    if (sideLen <= 1) {
        return res;
    }

    const int padH = std::max(0, sideLen - cropped.rows);
    const int padW = std::max(0, sideLen - cropped.cols);
    const int left = padW / 2;
    const int top = padH / 2;
    const int right = padW - left;
    const int bottom = padH - top;

    cv::copyMakeBorder(cropped, res.image, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    res.clippedBox = cv::Rect2f(static_cast<float>(x1),
                                static_cast<float>(y1),
                                static_cast<float>(x2 - x1),
                                static_cast<float>(y2 - y1));
    res.bias = cv::Point2f(static_cast<float>(x1 - left),
                           static_cast<float>(y1 - top));
    res.valid = true;
    return res;
}

std::vector<float> matToRgbFloatNhwc(const cv::Mat& bgrSquare) {
    cv::Mat rgb;
    cv::cvtColor(bgrSquare, rgb, cv::COLOR_BGR2RGB);
    cv::Mat rgbFloat;
    rgb.convertTo(rgbFloat, CV_32FC3, 1.0 / 255.0);
    if (!rgbFloat.isContinuous()) {
        rgbFloat = rgbFloat.clone();
    }
    const std::size_t count = static_cast<std::size_t>(rgbFloat.rows) *
                              static_cast<std::size_t>(rgbFloat.cols) * 3;
    const float* ptr = rgbFloat.ptr<float>(0);
    return std::vector<float>(ptr, ptr + count);
}

}  // namespace

std::vector<cv::Point2f> generatePalmAnchors() {
    std::vector<cv::Point2f> anchors;
    anchors.reserve(2016);
    constexpr std::array<std::pair<int, int>, 2> kStages = {{{24, 2}, {12, 6}}};
    for (const auto& [grid, perCell] : kStages) {
        for (int y = 0; y < grid; ++y) {
            const float cy = (static_cast<float>(y) + 0.5f) / static_cast<float>(grid);
            for (int x = 0; x < grid; ++x) {
                const float cx = (static_cast<float>(x) + 0.5f) / static_cast<float>(grid);
                for (int k = 0; k < perCell; ++k) {
                    anchors.emplace_back(cx, cy);
                }
            }
        }
    }
    return anchors;
}

struct PalmDetector::Impl {
    Ort::Session session;
    std::string inputName;
    std::vector<std::string> outputNames;
    std::vector<const char*> outputNamePtrs;
    std::size_t regressorOutputIdx = 0;
    std::size_t scoreOutputIdx = 1;
    std::vector<cv::Point2f> anchors;
    float scoreThreshold;
    float nmsThreshold;
    int topK;

    Impl(const std::string& modelPath, float scoreThresh, float nmsThresh, int k)
        : session(sharedOrtEnv(), modelPath.c_str(), makeSessionOptions()),
          anchors(generatePalmAnchors()),
          scoreThreshold(scoreThresh),
          nmsThreshold(nmsThresh),
          topK(k) {
        Ort::AllocatorWithDefaultOptions alloc;
        if (session.GetInputCount() < 1 || session.GetOutputCount() < 2) {
            throw std::runtime_error("Palm model has unexpected input/output count");
        }
        inputName = session.GetInputNameAllocated(0, alloc).get();

        const std::size_t outCount = session.GetOutputCount();
        outputNames.reserve(outCount);
        for (std::size_t i = 0; i < outCount; ++i) {
            outputNames.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
            auto info = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
            auto shape = info.GetShape();
            if (!shape.empty()) {
                const int64_t lastDim = shape.back();
                if (lastDim == 18) {
                    regressorOutputIdx = i;
                } else if (lastDim == 1) {
                    scoreOutputIdx = i;
                }
            }
        }
        outputNamePtrs.reserve(outCount);
        for (const auto& name : outputNames) {
            outputNamePtrs.push_back(name.c_str());
        }
    }
};

PalmDetector::PalmDetector(const std::string& modelPath,
                           float scoreThreshold,
                           float nmsThreshold,
                           int topK)
    : impl_(std::make_unique<Impl>(modelPath, scoreThreshold, nmsThreshold, topK)) {}

PalmDetector::~PalmDetector() = default;
PalmDetector::PalmDetector(PalmDetector&&) noexcept = default;
PalmDetector& PalmDetector::operator=(PalmDetector&&) noexcept = default;

const std::string& PalmDetector::inputName() const { return impl_->inputName; }
const std::vector<std::string>& PalmDetector::outputNames() const { return impl_->outputNames; }

std::vector<PalmDetection> PalmDetector::detect(const cv::Mat& bgrFrame) const {
    if (bgrFrame.empty()) {
        return {};
    }

    const int origW = bgrFrame.cols;
    const int origH = bgrFrame.rows;
    const float ratio = std::min(static_cast<float>(kPalmInputSize) / static_cast<float>(origW),
                                 static_cast<float>(kPalmInputSize) / static_cast<float>(origH));
    const int resizedW = std::max(1, static_cast<int>(origW * ratio));
    const int resizedH = std::max(1, static_cast<int>(origH * ratio));

    cv::Mat resized;
    cv::resize(bgrFrame, resized, cv::Size(resizedW, resizedH));

    const int padW = kPalmInputSize - resizedW;
    const int padH = kPalmInputSize - resizedH;
    const int left = padW / 2;
    const int top = padH / 2;
    const int right = padW - left;
    const int bottom = padH - top;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    std::vector<float> inputData = matToRgbFloatNhwc(padded);
    const std::array<int64_t, 4> inputShape = {1, kPalmInputSize, kPalmInputSize, 3};
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, inputData.data(), inputData.size(), inputShape.data(), inputShape.size());

    const char* inputNames[] = {impl_->inputName.c_str()};
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr},
                                      inputNames, &inputTensor, 1,
                                      impl_->outputNamePtrs.data(),
                                      impl_->outputNamePtrs.size());

    const float* regressors = outputs[impl_->regressorOutputIdx].GetTensorData<float>();
    const float* scoresRaw = outputs[impl_->scoreOutputIdx].GetTensorData<float>();

    const float scale = static_cast<float>(std::max(origW, origH));
    const float padBiasX = static_cast<float>(left) / ratio;
    const float padBiasY = static_cast<float>(top) / ratio;

    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<std::size_t> candidateAnchorIdx;
    boxes.reserve(64);
    scores.reserve(64);
    candidateAnchorIdx.reserve(64);

    const std::size_t numAnchors = impl_->anchors.size();
    for (std::size_t i = 0; i < numAnchors; ++i) {
        const float score = sigmoid(scoresRaw[i]);
        if (score < impl_->scoreThreshold) {
            continue;
        }
        const float* reg = regressors + i * 18;
        const cv::Point2f& anchor = impl_->anchors[i];

        const float cx = reg[0] / kPalmInputSize + anchor.x;
        const float cy = reg[1] / kPalmInputSize + anchor.y;
        const float w = reg[2] / kPalmInputSize;
        const float h = reg[3] / kPalmInputSize;

        const float x1 = (cx - w * 0.5f) * scale - padBiasX;
        const float y1 = (cy - h * 0.5f) * scale - padBiasY;
        const float bw = w * scale;
        const float bh = h * scale;

        boxes.emplace_back(x1, y1, bw, bh);
        scores.push_back(score);
        candidateAnchorIdx.push_back(i);
    }

    if (boxes.empty()) {
        return {};
    }

    std::vector<int> keepIndices;
    cv::dnn::NMSBoxes(boxes, scores, impl_->scoreThreshold, impl_->nmsThreshold,
                      keepIndices, 1.0f, impl_->topK);

    std::vector<PalmDetection> detections;
    detections.reserve(keepIndices.size());
    for (int idx : keepIndices) {
        const std::size_t anchorIdx = candidateAnchorIdx[static_cast<std::size_t>(idx)];
        const float* reg = regressors + anchorIdx * 18;
        const cv::Point2f& anchor = impl_->anchors[anchorIdx];
        const cv::Rect2d& b = boxes[static_cast<std::size_t>(idx)];

        PalmDetection det{};
        det.bbox = cv::Rect2f(static_cast<float>(b.x), static_cast<float>(b.y),
                              static_cast<float>(b.width), static_cast<float>(b.height));
        det.score = scores[static_cast<std::size_t>(idx)];
        for (std::size_t lm = 0; lm < 7; ++lm) {
            const float lx = (reg[4 + lm * 2] / kPalmInputSize + anchor.x) * scale - padBiasX;
            const float ly = (reg[4 + lm * 2 + 1] / kPalmInputSize + anchor.y) * scale - padBiasY;
            det.landmarks[lm] = cv::Point2f(lx, ly);
        }
        detections.push_back(det);
    }

    std::sort(detections.begin(), detections.end(),
              [](const PalmDetection& a, const PalmDetection& b) { return a.score > b.score; });
    return detections;
}

struct HandPoseEstimator::Impl {
    Ort::Session session;
    std::string inputName;
    std::vector<std::string> outputNames;
    std::vector<const char*> outputNamePtrs;
    std::size_t landmarksIdx = 0;
    std::size_t confIdx = 1;
    std::size_t handednessIdx = 2;
    float confThreshold;

    Impl(const std::string& modelPath, float confThresh)
        : session(sharedOrtEnv(), modelPath.c_str(), makeSessionOptions()),
          confThreshold(confThresh) {
        Ort::AllocatorWithDefaultOptions alloc;
        if (session.GetInputCount() < 1 || session.GetOutputCount() < 3) {
            throw std::runtime_error("Hand pose model has unexpected input/output count");
        }
        inputName = session.GetInputNameAllocated(0, alloc).get();

        const std::size_t outCount = session.GetOutputCount();
        outputNames.reserve(outCount);
        std::vector<std::size_t> scalarOutputs;
        for (std::size_t i = 0; i < outCount; ++i) {
            const std::string name = session.GetOutputNameAllocated(i, alloc).get();
            outputNames.push_back(name);
            auto info = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
            auto shape = info.GetShape();
            const int64_t lastDim = shape.empty() ? 0 : shape.back();
            if (lastDim == 63) {
                // Distinguish screen landmarks vs world landmarks by name when available.
                if (name.find("world") == std::string::npos &&
                    name.find("Identity_3") == std::string::npos &&
                    landmarksIdx == 0) {
                    landmarksIdx = i;
                }
            } else if (lastDim == 1) {
                scalarOutputs.push_back(i);
            }
        }
        // In MediaPipe's handpose_estimation_mediapipe_2023feb.onnx:
        // Identity (landmarks, 63), Identity_1 (confidence, 1),
        // Identity_2 (handedness, 1), Identity_3 (world landmarks, 63).
        for (std::size_t i = 0; i < outCount; ++i) {
            if (outputNames[i] == "Identity") landmarksIdx = i;
            else if (outputNames[i] == "Identity_1") confIdx = i;
            else if (outputNames[i] == "Identity_2") handednessIdx = i;
        }
        if (scalarOutputs.size() >= 2 &&
            outputNames[confIdx] != "Identity_1" &&
            outputNames[handednessIdx] != "Identity_2") {
            confIdx = scalarOutputs[0];
            handednessIdx = scalarOutputs[1];
        }

        outputNamePtrs.reserve(outCount);
        for (const auto& name : outputNames) {
            outputNamePtrs.push_back(name.c_str());
        }
    }
};

HandPoseEstimator::HandPoseEstimator(const std::string& modelPath, float confThreshold)
    : impl_(std::make_unique<Impl>(modelPath, confThreshold)) {}

HandPoseEstimator::~HandPoseEstimator() = default;
HandPoseEstimator::HandPoseEstimator(HandPoseEstimator&&) noexcept = default;
HandPoseEstimator& HandPoseEstimator::operator=(HandPoseEstimator&&) noexcept = default;

const std::string& HandPoseEstimator::inputName() const { return impl_->inputName; }
const std::vector<std::string>& HandPoseEstimator::outputNames() const { return impl_->outputNames; }

bool HandPoseEstimator::estimate(const cv::Mat& bgrFrame,
                                 const PalmDetection& palm,
                                 HandSkeleton& outHand) const {
    if (bgrFrame.empty()) {
        return false;
    }

    // 1. Pre-crop with generous padding for rotation.
    const CropResult preCrop = cropAndPadFromBox(bgrFrame, palm.bbox, 0.0f, 4.0f, true);
    if (!preCrop.valid) {
        return false;
    }

    // Shift palm landmarks into pre-cropped image coordinates.
    std::array<cv::Point2f, 7> lm{};
    for (std::size_t i = 0; i < 7; ++i) {
        lm[i] = palm.landmarks[i] - preCrop.bias;
    }

    const cv::Point2f p1 = lm[0];  // Wrist / palm base
    const cv::Point2f p2 = lm[2];  // Middle finger MCP base
    const double radians = kPi * 0.5 - std::atan2(-(p2.y - p1.y), p2.x - p1.x);
    const double wrappedRadians = radians - 2.0 * kPi * std::floor((radians + kPi) / (2.0 * kPi));

    const cv::Point2f localBboxCenter(
        preCrop.clippedBox.x - preCrop.bias.x + preCrop.clippedBox.width * 0.5f,
        preCrop.clippedBox.y - preCrop.bias.y + preCrop.clippedBox.height * 0.5f);

    const double cosA = std::cos(wrappedRadians);
    const double sinA = std::sin(wrappedRadians);
    // Same convention as cv::getRotationMatrix2D(localBboxCenter, angleDeg, 1.0):
    // x' = cosA * (x - cx) + sinA * (y - cy) + cx
    // y' = -sinA * (x - cx) + cosA * (y - cy) + cy
    const double r00 = cosA;
    const double r01 = sinA;
    const double r02 = (1.0 - cosA) * localBboxCenter.x - sinA * localBboxCenter.y;
    const double r10 = -sinA;
    const double r11 = cosA;
    const double r12 = sinA * localBboxCenter.x + (1.0 - cosA) * localBboxCenter.y;
    const cv::Matx23d rotMat(r00, r01, r02, r10, r11, r12);

    cv::Mat rotatedImage;
    cv::warpAffine(preCrop.image, rotatedImage, rotMat, preCrop.image.size());

    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    for (std::size_t i = 0; i < 7; ++i) {
        const float rx = static_cast<float>(r00 * lm[i].x + r01 * lm[i].y + r02);
        const float ry = static_cast<float>(r10 * lm[i].x + r11 * lm[i].y + r12);
        minX = std::min(minX, rx);
        minY = std::min(minY, ry);
        maxX = std::max(maxX, rx);
        maxY = std::max(maxY, ry);
    }

    const cv::Rect2f rotatedPalmBox(minX, minY, maxX - minX, maxY - minY);
    const CropResult handCrop = cropAndPadFromBox(rotatedImage, rotatedPalmBox, -0.4f, 3.0f, false);
    if (!handCrop.valid) {
        return false;
    }

    cv::Mat handInput;
    cv::resize(handCrop.image, handInput, cv::Size(kHandInputSize, kHandInputSize), 0, 0, cv::INTER_AREA);

    std::vector<float> inputData = matToRgbFloatNhwc(handInput);
    const std::array<int64_t, 4> inputShape = {1, kHandInputSize, kHandInputSize, 3};
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, inputData.data(), inputData.size(), inputShape.data(), inputShape.size());

    const char* inputNames[] = {impl_->inputName.c_str()};
    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr},
                                      inputNames, &inputTensor, 1,
                                      impl_->outputNamePtrs.data(),
                                      impl_->outputNamePtrs.size());

    const float conf = outputs[impl_->confIdx].GetTensorData<float>()[0];
    if (conf < impl_->confThreshold) {
        return false;
    }

    const float handednessVal = outputs[impl_->handednessIdx].GetTensorData<float>()[0];
    const float* landmarks = outputs[impl_->landmarksIdx].GetTensorData<float>();

    // Inverse mapping from 224x224 upright hand crop back to full frame coordinates.
    const float scale = std::max(handCrop.clippedBox.width, handCrop.clippedBox.height) /
                        static_cast<float>(kHandInputSize);
    const double cropCenterX = handCrop.clippedBox.x + handCrop.clippedBox.width * 0.5;
    const double cropCenterY = handCrop.clippedBox.y + handCrop.clippedBox.height * 0.5;

    // Inverse of affine matrix R (pure rotation + translation): p = R^T * (q - t).
    const double origCenterX = r00 * (cropCenterX - r02) + r10 * (cropCenterY - r12);
    const double origCenterY = r01 * (cropCenterX - r02) + r11 * (cropCenterY - r12);

    const float invW = 1.0f / static_cast<float>(bgrFrame.cols);
    const float invH = 1.0f / static_cast<float>(bgrFrame.rows);

    outHand = HandSkeleton{};
    outHand.handedness = (handednessVal >= 0.5f) ? Handedness::Right : Handedness::Left;

    for (std::size_t i = 0; i < kJointCount; ++i) {
        const float ux = (landmarks[i * 3] - kHandInputSize * 0.5f) * scale;
        const float uy = (landmarks[i * 3 + 1] - kHandInputSize * 0.5f) * scale;

        // Apply R^T to rotate upright offsets back to frame orientation.
        const double rx = r00 * ux + r10 * uy;
        const double ry = r01 * ux + r11 * uy;

        const float imgX = static_cast<float>(rx + origCenterX) + preCrop.bias.x;
        const float imgY = static_cast<float>(ry + origCenterY) + preCrop.bias.y;

        Joint& j = outHand.joints[i];
        j.position.x = imgX * invW;
        j.position.y = imgY * invH;
        j.confidence = conf;
        j.valid = true;
    }

    return true;
}

}  // namespace handtracker
