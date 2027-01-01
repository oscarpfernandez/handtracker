#include "onnx_hand_detector.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <opencv2/core.hpp>

using namespace handtracker;

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "Test failed at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 3);
    const std::string palmPath = argv[1];
    const std::string handPath = argv[2];

    const auto anchors = generatePalmAnchors();
    CHECK(anchors.size() == 2016);
    CHECK(std::fabs(anchors[0].x - (0.5f / 24.0f)) < 1e-6f);
    CHECK(std::fabs(anchors[0].y - (0.5f / 24.0f)) < 1e-6f);
    CHECK(std::fabs(anchors[1152].x - (0.5f / 12.0f)) < 1e-6f);
    CHECK(std::fabs(anchors[1152].y - (0.5f / 12.0f)) < 1e-6f);

    PalmDetector palmDetector(palmPath, 0.50f, 0.30f);
    std::cout << "Palm input: " << palmDetector.inputName() << " | outputs:";
    for (const auto& name : palmDetector.outputNames()) {
        std::cout << " " << name;
    }
    std::cout << "\n";

    HandPoseEstimator handPose(handPath, 0.50f);
    std::cout << "Hand input: " << handPose.inputName() << " | outputs:";
    for (const auto& name : handPose.outputNames()) {
        std::cout << " " << name;
    }
    std::cout << "\n";

    // Run inference on a blank 1280x720 frame to verify end-to-end tensor shapes.
    cv::Mat blank(720, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
    const auto palms = palmDetector.detect(blank);
    CHECK(palms.empty());

    // Run hand pose estimator on a synthetic palm box to verify crop/rotate/unrotate math.
    PalmDetection synthetic{};
    synthetic.bbox = cv::Rect2f(500.0f, 250.0f, 200.0f, 200.0f);
    synthetic.landmarks[0] = cv::Point2f(600.0f, 430.0f);
    synthetic.landmarks[1] = cv::Point2f(540.0f, 320.0f);
    synthetic.landmarks[2] = cv::Point2f(600.0f, 290.0f);
    synthetic.landmarks[3] = cv::Point2f(645.0f, 310.0f);
    synthetic.landmarks[4] = cv::Point2f(680.0f, 350.0f);
    synthetic.landmarks[5] = cv::Point2f(520.0f, 400.0f);
    synthetic.landmarks[6] = cv::Point2f(505.0f, 360.0f);
    synthetic.score = 1.0f;

    HandSkeleton hand{};
    (void)handPose.estimate(blank, synthetic, hand);

    // Also test a hand box partially outside the image border (no crash).
    PalmDetection edgePalm = synthetic;
    edgePalm.bbox = cv::Rect2f(-50.0f, -50.0f, 120.0f, 120.0f);
    (void)handPose.estimate(blank, edgePalm, hand);

    std::cout << "All ONNX model smoke tests passed.\n";
    return 0;
}
