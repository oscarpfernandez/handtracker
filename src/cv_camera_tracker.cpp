#include "hand_skeleton.hpp"
#include "onnx_hand_detector.hpp"
#include "platform_tracker.hpp"
#include "pose_library.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

namespace handtracker {

namespace {

constexpr const char* kWindowName = "Hand Skeleton Tracker (C++17 + OpenCV + ONNX Runtime)";
constexpr std::size_t kMaxLabelLength = 32;

cv::Scalar colorForFinger(FingerGroup group) {
    // OpenCV uses BGR ordering.
    switch (group) {
        case FingerGroup::Thumb:  return cv::Scalar(72, 140, 252);
        case FingerGroup::Index:  return cv::Scalar(148, 214, 56);
        case FingerGroup::Middle: return cv::Scalar(250, 184, 64);
        case FingerGroup::Ring:   return cv::Scalar(250, 122, 184);
        case FingerGroup::Little: return cv::Scalar(148, 96, 250);
        case FingerGroup::Palm:   return cv::Scalar(235, 228, 218);
    }
    return cv::Scalar(255, 255, 255);
}

void drawSkeleton(cv::Mat& frame,
                  const std::vector<HandSkeleton>& hands,
                  const std::vector<PoseMatch>& matches,
                  bool showLabels,
                  bool showPalmArch) {
    const int w = frame.cols;
    const int h = frame.rows;
    const double scale = std::clamp(static_cast<double>(w) / 1280.0, 0.65, 1.8);

    for (std::size_t hIdx = 0; hIdx < hands.size(); ++hIdx) {
        const auto& hand = hands[hIdx];

        // 1. Bones and phalanges (dark halo first, then finger-colored line).
        for (const auto& bone : kHandBones) {
            if (bone.group == FingerGroup::Palm && !showPalmArch) {
                continue;
            }
            const Joint& a = hand.joints[static_cast<std::size_t>(bone.from)];
            const Joint& b = hand.joints[static_cast<std::size_t>(bone.to)];
            if (!a.valid || !b.valid) {
                continue;
            }
            const cv::Point pa(static_cast<int>(a.position.x * w),
                               static_cast<int>(a.position.y * h));
            const cv::Point pb(static_cast<int>(b.position.x * w),
                               static_cast<int>(b.position.y * h));
            const int thickness = std::max(1, static_cast<int>((bone.isPhalange ? 4.0 : 2.5) * scale));

            cv::line(frame, pa, pb, cv::Scalar(16, 18, 22), thickness + 3, cv::LINE_AA);
            cv::line(frame, pa, pb, colorForFinger(bone.group), thickness, cv::LINE_AA);
        }

        // 2. Joints
        for (std::size_t i = 0; i < kJointCount; ++i) {
            const Joint& j = hand.joints[i];
            if (!j.valid) {
                continue;
            }
            const JointId id = static_cast<JointId>(i);
            const cv::Point p(static_cast<int>(j.position.x * w),
                              static_cast<int>(j.position.y * h));
            const bool isWrist = (id == JointId::Wrist);
            const bool isTip = isTipJoint(id);
            const int radius = std::max(2, static_cast<int>((isWrist ? 6.5 : (isTip ? 5.8 : 4.2)) * scale));

            const cv::Scalar fill = isWrist
                ? cv::Scalar(64, 217, 250)
                : (isTip ? cv::Scalar(255, 255, 255) : cv::Scalar(242, 246, 252));
            cv::circle(frame, p, radius, fill, cv::FILLED, cv::LINE_AA);
            cv::circle(frame, p, radius, cv::Scalar(20, 24, 34), std::max(1, static_cast<int>(1.6 * scale)), cv::LINE_AA);

            if (showLabels) {
                const std::string label(jointName(id));
                const double fontScale = 0.36 * scale;
                int baseline = 0;
                const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);
                const cv::Point origin(p.x + radius + 4, p.y + ts.height / 2);
                cv::rectangle(frame,
                              cv::Point(origin.x - 2, origin.y - ts.height - 2),
                              cv::Point(origin.x + ts.width + 2, origin.y + 3),
                              cv::Scalar(12, 14, 18), cv::FILLED);
                cv::putText(frame, label, origin, cv::FONT_HERSHEY_SIMPLEX, fontScale,
                            cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }
        }

        // 3. Handedness / identified pose badge near wrist
        const Joint& wrist = hand.joints[static_cast<std::size_t>(JointId::Wrist)];
        if (wrist.valid) {
            const bool hasMatch = (hIdx < matches.size() && matches[hIdx].matched);
            char badge[128];
            if (hasMatch) {
                const int pct = static_cast<int>(std::round(matches[hIdx].similarity * 100.0f));
                std::snprintf(badge, sizeof(badge), "%s (%d%%)",
                              matches[hIdx].label.c_str(), pct);
            } else {
                const auto name = handednessName(hand.handedness);
                std::snprintf(badge, sizeof(badge), "%.*s #%d",
                              static_cast<int>(name.size()), name.data(), hand.trackId);
            }

            const double fontScale = (hasMatch ? 0.62 : 0.52) * scale;
            int baseline = 0;
            const cv::Size ts = cv::getTextSize(badge, cv::FONT_HERSHEY_SIMPLEX, fontScale, hasMatch ? 2 : 1, &baseline);
            const int px = static_cast<int>(wrist.position.x * w) - ts.width / 2;
            const int py = std::min(h - 10, static_cast<int>(wrist.position.y * h) + static_cast<int>(30 * scale));
            const cv::Scalar bg = hasMatch ? cv::Scalar(34, 128, 56) : cv::Scalar(16, 20, 28);
            const cv::Scalar border = hasMatch ? cv::Scalar(110, 240, 140) : cv::Scalar(90, 100, 118);

            const cv::Rect pill(px - 8, py - ts.height - 6, ts.width + 16, ts.height + 12);
            cv::rectangle(frame, pill, bg, cv::FILLED);
            cv::rectangle(frame, pill, border, 1, cv::LINE_AA);
            cv::putText(frame, badge, cv::Point(px, py), cv::FONT_HERSHEY_SIMPLEX,
                        fontScale, cv::Scalar(248, 252, 248), hasMatch ? 2 : 1, cv::LINE_AA);
        }
    }
}

void drawGhostSnapshot(cv::Mat& frame, const HandSkeleton& hand) {
    const int w = frame.cols;
    const int h = frame.rows;
    for (const auto& bone : kHandBones) {
        const Joint& a = hand.joints[static_cast<std::size_t>(bone.from)];
        const Joint& b = hand.joints[static_cast<std::size_t>(bone.to)];
        if (!a.valid || !b.valid) continue;
        cv::line(frame,
                 cv::Point(static_cast<int>(a.position.x * w), static_cast<int>(a.position.y * h)),
                 cv::Point(static_cast<int>(b.position.x * w), static_cast<int>(b.position.y * h)),
                 cv::Scalar(120, 250, 160), 3, cv::LINE_AA);
    }
}

void drawPoseList(cv::Mat& frame,
                  const PoseLibrary& library,
                  const std::vector<PoseMatch>& matches) {
    const auto summary = library.labelSummary();
    std::unordered_set<std::string> activeLabels;
    for (const auto& m : matches) {
        if (m.matched) {
            activeLabels.insert(m.label);
        }
    }

    std::vector<std::string> lines;
    lines.push_back("Saved Poses (" + std::to_string(library.sampleCount()) + ")");
    if (summary.empty()) {
        lines.push_back("  (none - press N)");
    } else {
        const std::size_t maxRows = 12;
        for (std::size_t i = 0; i < std::min(summary.size(), maxRows); ++i) {
            const bool active = activeLabels.count(summary[i].first) > 0;
            lines.push_back(std::string(active ? "> " : "  ") +
                            summary[i].first + " (" + std::to_string(summary[i].second) + ")");
        }
        if (summary.size() > maxRows) {
            lines.push_back("  +" + std::to_string(summary.size() - maxRows) + " more...");
        }
    }

    const double fontScale = 0.46;
    int baseline = 0;
    int maxW = 0;
    int totalH = 12;
    const int lineH = 20;
    for (const auto& line : lines) {
        const cv::Size s = cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);
        maxW = std::max(maxW, s.width);
        totalH += lineH;
    }

    const int boxW = maxW + 24;
    const int boxH = totalH + 6;
    const int x = frame.cols - boxW - 12;
    const int y = 12;
    if (x < 0 || y + boxH > frame.rows) {
        return;
    }

    cv::Mat roi = frame(cv::Rect(x, y, boxW, boxH));
    cv::Mat dark(roi.size(), roi.type(), cv::Scalar(14, 18, 26));
    cv::addWeighted(dark, 0.72, roi, 0.28, 0.0, roi);
    cv::rectangle(frame, cv::Rect(x, y, boxW, boxH), cv::Scalar(70, 82, 98), 1);

    for (std::size_t i = 0; i < lines.size(); ++i) {
        cv::Scalar color(220, 228, 238);
        int thickness = 1;
        if (i == 0) {
            color = cv::Scalar(245, 248, 252);
            thickness = 1;
        } else if (lines[i].rfind("> ", 0) == 0) {
            color = cv::Scalar(110, 245, 145);
            thickness = 2;
        }
        cv::putText(frame, lines[i],
                    cv::Point(x + 10, y + 22 + static_cast<int>(i) * lineH),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, color, thickness, cv::LINE_AA);
    }
}

void drawHud(cv::Mat& frame,
             std::size_t handCount,
             double fps,
             float poseThreshold,
             bool smoothingEnabled,
             bool mirror,
             const std::string& toast,
             bool toastIsError) {
    char line1[160];
    std::snprintf(line1, sizeof(line1),
                  "Hands: %zu  |  %.1f FPS  |  Pose thr: %.2f  |  Smooth: %s  |  Mirror: %s",
                  handCount, fps, poseThreshold, smoothingEnabled ? "on" : "off", mirror ? "on" : "off");
    const std::string line2 =
        "N save pose | X undo | R reload | +/- thr | C list | L labels | S smooth | M mirror | Q quit";

    const double fontScale = 0.46;
    int baseline = 0;
    const cv::Size s1 = cv::getTextSize(line1, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);
    const cv::Size s2 = cv::getTextSize(line2, cv::FONT_HERSHEY_SIMPLEX, fontScale * 0.90, 1, &baseline);
    const int boxW = std::max(s1.width, s2.width) + 22;
    const int boxH = s1.height + s2.height + 24;

    const cv::Rect rect(12, 12, std::min(boxW, frame.cols - 24), std::min(boxH, frame.rows - 24));
    if (rect.width > 0 && rect.height > 0) {
        cv::Mat roi = frame(rect);
        cv::Mat dark(roi.size(), roi.type(), cv::Scalar(14, 18, 26));
        cv::addWeighted(dark, 0.72, roi, 0.28, 0.0, roi);
    }

    cv::putText(frame, line1, cv::Point(22, 12 + s1.height + 8),
                cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(245, 248, 252), 1, cv::LINE_AA);
    cv::putText(frame, line2, cv::Point(22, 12 + s1.height + s2.height + 16),
                cv::FONT_HERSHEY_SIMPLEX, fontScale * 0.90, cv::Scalar(200, 210, 224), 1, cv::LINE_AA);

    if (!toast.empty()) {
        const cv::Size ts = cv::getTextSize(toast, cv::FONT_HERSHEY_SIMPLEX, 0.62, 2, &baseline);
        const cv::Point tp((frame.cols - ts.width) / 2, frame.rows - 28);
        const cv::Scalar bg = toastIsError ? cv::Scalar(34, 34, 150) : cv::Scalar(24, 110, 48);
        cv::rectangle(frame,
                      cv::Point(tp.x - 12, tp.y - ts.height - 8),
                      cv::Point(tp.x + ts.width + 12, tp.y + 8),
                      bg, cv::FILLED);
        cv::putText(frame, toast, tp, cv::FONT_HERSHEY_SIMPLEX, 0.62,
                    cv::Scalar(248, 252, 248), 2, cv::LINE_AA);
    }
}

void drawNamingPrompt(cv::Mat& frame,
                      const std::string& inputText,
                      const HandSkeleton& snapshot) {
    drawGhostSnapshot(frame, snapshot);

    const std::string line1 = "Save pose (" + std::string(handednessName(snapshot.handedness)) +
                              " #" + std::to_string(snapshot.trackId) + ") as: " + inputText + "_";
    const std::string line2 = "Type label  |  Enter: save  |  Backspace: delete  |  Esc: cancel";

    const double scale1 = 0.68;
    const double scale2 = 0.48;
    int baseline = 0;
    const cv::Size s1 = cv::getTextSize(line1, cv::FONT_HERSHEY_SIMPLEX, scale1, 2, &baseline);
    const cv::Size s2 = cv::getTextSize(line2, cv::FONT_HERSHEY_SIMPLEX, scale2, 1, &baseline);

    const int boxW = std::min(frame.cols - 40, std::max(s1.width, s2.width) + 40);
    const int boxH = s1.height + s2.height + 42;
    const int x = (frame.cols - boxW) / 2;
    const int y = frame.rows - boxH - 28;
    if (x < 0 || y < 0) {
        return;
    }

    const cv::Rect rect(x, y, boxW, boxH);
    cv::Mat roi = frame(rect);
    cv::Mat dark(roi.size(), roi.type(), cv::Scalar(16, 26, 40));
    cv::addWeighted(dark, 0.88, roi, 0.12, 0.0, roi);
    cv::rectangle(frame, rect, cv::Scalar(110, 240, 145), 2, cv::LINE_AA);

    cv::putText(frame, line1, cv::Point(x + 20, y + 16 + s1.height),
                cv::FONT_HERSHEY_SIMPLEX, scale1, cv::Scalar(248, 255, 248), 2, cv::LINE_AA);
    cv::putText(frame, line2, cv::Point(x + 20, y + 28 + s1.height + s2.height),
                cv::FONT_HERSHEY_SIMPLEX, scale2, cv::Scalar(195, 215, 205), 1, cv::LINE_AA);
}

}  // namespace

int runHandTracker(const TrackerConfig& config) {
    std::unique_ptr<PalmDetector> palmDetector;
    std::unique_ptr<HandPoseEstimator> handPose;
    try {
        palmDetector = std::make_unique<PalmDetector>(config.palmModelPath, config.palmScoreThreshold);
        handPose = std::make_unique<HandPoseEstimator>(config.handPoseModelPath, config.minConfidence);
    } catch (const std::exception& e) {
        std::cerr << "Error loading ONNX models: " << e.what() << "\n"
                  << "Expected:\n"
                  << "  palm model: " << config.palmModelPath << "\n"
                  << "  hand model: " << config.handPoseModelPath << "\n";
        return 1;
    }

    PoseOptions poseOptions{};
    poseOptions.maxDistance = config.poseMaxDistance;
    poseOptions.rotationInvariant = config.poseRotationInvariant;
    poseOptions.mirrorInvariant = config.poseMirrorInvariant;
    PoseLibrary poseLibrary(poseOptions);

    if (std::filesystem::exists(config.posesPath)) {
        std::string loadErr;
        if (poseLibrary.loadFromFile(config.posesPath, &loadErr)) {
            std::cout << "Loaded " << poseLibrary.sampleCount() << " pose sample(s) from "
                      << config.posesPath << "\n";
        } else {
            std::cerr << "Warning: " << loadErr << "\n";
        }
    }

    cv::VideoCapture cap(config.cameraIndex);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera index " << config.cameraIndex << ".\n";
        return 1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    HandTrackerFilter filter(config.smoothingAlpha, config.minConfidence);
    bool mirror = config.mirror;
    bool showLabels = config.showLabels;
    bool showPalmArch = config.showPalmArch;
    bool showHud = config.showHud;
    bool showPoseList = config.showPoseList;
    bool smoothingEnabled = config.smoothingAlpha < 0.999f;

    bool namingMode = false;
    std::string pendingLabel;
    HandSkeleton pendingSnapshot{};

    std::string toast;
    bool toastIsError = false;
    auto toastUntil = std::chrono::steady_clock::now();
    auto showToast = [&](const std::string& msg, bool isErr = false) {
        toast = msg;
        toastIsError = isErr;
        toastUntil = std::chrono::steady_clock::now() + std::chrono::milliseconds(2400);
    };

    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
    cv::resizeWindow(kWindowName, 1280, 720);

    cv::Mat frame;
    double smoothedFps = 0.0;
    auto lastTime = std::chrono::steady_clock::now();
    bool firstFrame = true;

    while (true) {
        if (!cap.read(frame) || frame.empty()) {
            std::cerr << "Error: Failed to capture frame from camera.\n";
            break;
        }

        const auto now = std::chrono::steady_clock::now();
        if (!firstFrame) {
            const double dt = std::chrono::duration<double>(now - lastTime).count();
            if (dt > 1e-4) {
                const double instFps = 1.0 / dt;
                smoothedFps = (smoothedFps == 0.0) ? instFps : (0.15 * instFps + 0.85 * smoothedFps);
            }
        }
        firstFrame = false;
        lastTime = now;

        if (mirror) {
            cv::flip(frame, frame, 1);
        }

        const auto palms = palmDetector->detect(frame);
        std::vector<HandSkeleton> detections;
        const std::size_t limit = std::min(palms.size(), static_cast<std::size_t>(std::max(1, config.maxHands)));
        detections.reserve(limit);
        for (std::size_t i = 0; i < limit; ++i) {
            HandSkeleton hand{};
            if (handPose->estimate(frame, palms[i], hand)) {
                detections.push_back(hand);
            }
        }

        const auto hands = filter.update(detections);
        std::vector<PoseMatch> matches;
        matches.reserve(hands.size());
        for (const auto& hand : hands) {
            matches.push_back(poseLibrary.identify(hand));
        }

        drawSkeleton(frame, hands, matches, showLabels, showPalmArch);
        if (now > toastUntil) {
            toast.clear();
        }
        if (showHud) {
            drawHud(frame, hands.size(), smoothedFps, poseLibrary.options().maxDistance,
                    smoothingEnabled, mirror, toast, toastIsError);
            if (showPoseList) {
                drawPoseList(frame, poseLibrary, matches);
            }
        }
        if (namingMode) {
            drawNamingPrompt(frame, pendingLabel, pendingSnapshot);
        }

        cv::imshow(kWindowName, frame);
        const int key = cv::waitKey(1) & 0xFF;

        if (namingMode) {
            if (key == 27) {  // Esc
                namingMode = false;
                pendingLabel.clear();
                showToast("Pose save cancelled");
            } else if (key == 13 || key == 10) {  // Enter
                const std::string clean = sanitizePoseLabel(pendingLabel);
                if (clean.empty()) {
                    showToast("Label cannot be empty", true);
                } else if (poseLibrary.addSample(clean, pendingSnapshot)) {
                    std::string err;
                    if (poseLibrary.saveToFile(config.posesPath, &err)) {
                        showToast("Saved \"" + clean + "\" to " + config.posesPath);
                    } else {
                        showToast(err, true);
                    }
                } else {
                    showToast("Could not extract valid pose descriptor", true);
                }
                namingMode = false;
                pendingLabel.clear();
            } else if (key == 8 || key == 127) {  // Backspace
                if (!pendingLabel.empty()) {
                    pendingLabel.pop_back();
                }
            } else if (key >= 32 && key <= 126 && pendingLabel.size() < kMaxLabelLength) {
                pendingLabel.push_back(static_cast<char>(key));
            }
        } else {
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            } else if (key == 'n' || key == 'N') {
                if (hands.empty()) {
                    showToast("No hand visible to save", true);
                } else {
                    pendingSnapshot = hands.front();
                    pendingLabel.clear();
                    namingMode = true;
                }
            } else if (key == 'x' || key == 'X') {
                const std::string removed = poseLibrary.removeLastSample();
                if (removed.empty()) {
                    showToast("No saved poses to remove", true);
                } else {
                    std::string err;
                    if (poseLibrary.saveToFile(config.posesPath, &err)) {
                        showToast("Removed last \"" + removed + "\" sample");
                    } else {
                        showToast(err, true);
                    }
                }
            } else if (key == 'r' || key == 'R') {
                std::string err;
                if (poseLibrary.loadFromFile(config.posesPath, &err)) {
                    showToast("Reloaded " + std::to_string(poseLibrary.sampleCount()) + " sample(s)");
                } else {
                    showToast(err, true);
                }
            } else if (key == '+' || key == '=') {
                PoseOptions opts = poseLibrary.options();
                opts.maxDistance += 0.03f;
                poseLibrary.setOptions(opts);
            } else if (key == '-' || key == '_') {
                PoseOptions opts = poseLibrary.options();
                opts.maxDistance -= 0.03f;
                poseLibrary.setOptions(opts);
            } else if (key == 'c' || key == 'C') {
                showPoseList = !showPoseList;
            } else if (key == 'l' || key == 'L') {
                showLabels = !showLabels;
            } else if (key == 'm' || key == 'M') {
                mirror = !mirror;
                filter.reset();
            } else if (key == 'p' || key == 'P') {
                showPalmArch = !showPalmArch;
            } else if (key == 'h' || key == 'H') {
                showHud = !showHud;
            } else if (key == 's' || key == 'S') {
                smoothingEnabled = !smoothingEnabled;
                filter.setAlpha(smoothingEnabled ? config.smoothingAlpha : 1.0f);
            }
        }

        if (cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) < 1) {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}

}  // namespace handtracker
