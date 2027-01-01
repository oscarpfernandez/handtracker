#include "pose_library.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace handtracker;

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "Test failed at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

HandSkeleton makeOpenHand(float wx, float wy, float s) {
    HandSkeleton h{};
    auto set = [&](JointId id, float x, float y) {
        auto& j = h.joints[static_cast<std::size_t>(id)];
        j.position = {wx + x * s, wy + y * s};
        j.confidence = 0.95f;
        j.valid = true;
    };
    set(JointId::Wrist, 0.0f, 0.0f);
    set(JointId::ThumbCMC, -0.35f, -0.18f);
    set(JointId::ThumbMP, -0.62f, -0.40f);
    set(JointId::ThumbIP, -0.82f, -0.62f);
    set(JointId::ThumbTip, -0.98f, -0.82f);

    set(JointId::IndexMCP, -0.32f, -0.92f);
    set(JointId::IndexPIP, -0.36f, -1.32f);
    set(JointId::IndexDIP, -0.38f, -1.62f);
    set(JointId::IndexTip, -0.40f, -1.88f);

    set(JointId::MiddleMCP, 0.0f, -1.0f);
    set(JointId::MiddlePIP, 0.0f, -1.46f);
    set(JointId::MiddleDIP, 0.0f, -1.78f);
    set(JointId::MiddleTip, 0.0f, -2.06f);

    set(JointId::RingMCP, 0.30f, -0.92f);
    set(JointId::RingPIP, 0.34f, -1.32f);
    set(JointId::RingDIP, 0.36f, -1.62f);
    set(JointId::RingTip, 0.38f, -1.86f);

    set(JointId::LittleMCP, 0.56f, -0.78f);
    set(JointId::LittlePIP, 0.64f, -1.08f);
    set(JointId::LittleDIP, 0.68f, -1.32f);
    set(JointId::LittleTip, 0.72f, -1.52f);
    return h;
}

HandSkeleton makeFist(float wx, float wy, float s) {
    HandSkeleton h = makeOpenHand(wx, wy, s);
    auto set = [&](JointId id, float x, float y) {
        h.joints[static_cast<std::size_t>(id)].position = {wx + x * s, wy + y * s};
    };
    set(JointId::ThumbMP, -0.42f, -0.48f);
    set(JointId::ThumbIP, -0.22f, -0.68f);
    set(JointId::ThumbTip, 0.02f, -0.74f);

    set(JointId::IndexPIP, -0.30f, -0.82f);
    set(JointId::IndexDIP, -0.28f, -0.58f);
    set(JointId::IndexTip, -0.26f, -0.44f);

    set(JointId::MiddlePIP, 0.0f, -0.86f);
    set(JointId::MiddleDIP, 0.0f, -0.60f);
    set(JointId::MiddleTip, 0.0f, -0.44f);

    set(JointId::RingPIP, 0.28f, -0.82f);
    set(JointId::RingDIP, 0.26f, -0.58f);
    set(JointId::RingTip, 0.24f, -0.44f);

    set(JointId::LittlePIP, 0.50f, -0.70f);
    set(JointId::LittleDIP, 0.48f, -0.52f);
    set(JointId::LittleTip, 0.44f, -0.42f);
    return h;
}

HandSkeleton makePeace(float wx, float wy, float s) {
    HandSkeleton h = makeFist(wx, wy, s);
    auto set = [&](JointId id, float x, float y) {
        h.joints[static_cast<std::size_t>(id)].position = {wx + x * s, wy + y * s};
    };
    set(JointId::IndexPIP, -0.38f, -1.32f);
    set(JointId::IndexDIP, -0.46f, -1.62f);
    set(JointId::IndexTip, -0.54f, -1.88f);

    set(JointId::MiddlePIP, 0.12f, -1.44f);
    set(JointId::MiddleDIP, 0.22f, -1.74f);
    set(JointId::MiddleTip, 0.30f, -2.02f);
    return h;
}

HandSkeleton mirrorX(const HandSkeleton& src) {
    HandSkeleton out = src;
    const float wx = src.joints[0].position.x;
    for (auto& j : out.joints) {
        j.position.x = wx - (j.position.x - wx);
    }
    return out;
}

HandSkeleton rotateAroundWrist(const HandSkeleton& src, double rad) {
    HandSkeleton out = src;
    const auto wp = src.joints[0].position;
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    for (auto& j : out.joints) {
        const double dx = j.position.x - wp.x;
        const double dy = j.position.y - wp.y;
        j.position.x = static_cast<float>(wp.x + c * dx - s * dy);
        j.position.y = static_cast<float>(wp.y + s * dx + c * dy);
    }
    return out;
}

void testSanitizeAndIncomplete() {
    CHECK(sanitizePoseLabel("  Peace\tSign\n ") == "Peace Sign");
    CHECK(sanitizePoseLabel("   \t\n ") == "");

    PoseLibrary lib;
    HandSkeleton incomplete = makeOpenHand(0.5f, 0.8f, 0.1f);
    incomplete.joints[static_cast<std::size_t>(JointId::IndexTip)].valid = false;
    CHECK(!lib.addSample("Open", incomplete));
    CHECK(lib.empty());
}

void testTranslationScaleAndPoseDiscrimination() {
    PoseLibrary lib({0.28f, false, true});
    CHECK(lib.addSample("Open Palm", makeOpenHand(0.3f, 0.7f, 0.10f)));
    CHECK(lib.addSample("Fist", makeFist(0.5f, 0.6f, 0.14f)));
    CHECK(lib.addSample("Peace", makePeace(0.7f, 0.8f, 0.08f)));

    // Same pose translated and scaled drastically should still match with ~100% similarity.
    const PoseMatch openMatch = lib.identify(makeOpenHand(0.62f, 0.55f, 0.22f));
    CHECK(openMatch.matched);
    CHECK(openMatch.label == "Open Palm");
    CHECK(openMatch.distance < 1e-4f);
    CHECK(openMatch.similarity > 0.999f);

    const PoseMatch fistMatch = lib.identify(makeFist(0.20f, 0.85f, 0.06f));
    CHECK(fistMatch.matched);
    CHECK(fistMatch.label == "Fist");

    const PoseMatch peaceMatch = lib.identify(makePeace(0.45f, 0.75f, 0.18f));
    CHECK(peaceMatch.matched);
    CHECK(peaceMatch.label == "Peace");

    // Upside-down open hand should NOT match upright Open Palm when rotationInvariant=false.
    const PoseMatch upsideDown = lib.identify(rotateAroundWrist(makeOpenHand(0.5f, 0.5f, 0.12f), 3.14159265));
    CHECK(!upsideDown.matched || upsideDown.label != "Open Palm");
}

void testMirrorAndRotationOptions() {
    const HandSkeleton peace = makePeace(0.5f, 0.8f, 0.12f);
    const HandSkeleton peaceMirrored = mirrorX(peace);

    PoseLibrary mirrorLib({0.28f, false, true});
    CHECK(mirrorLib.addSample("Peace", peace));
    CHECK(mirrorLib.identify(peaceMirrored).matched);

    PoseLibrary exactSideLib({0.28f, false, false});
    CHECK(exactSideLib.addSample("Peace", peace));
    const PoseMatch exactRes = exactSideLib.identify(peaceMirrored);
    CHECK(exactRes.distance > 0.15f);

    // Rotation invariance allows matching a 90-degree rotated hand.
    PoseLibrary rotLib({0.28f, true, true});
    CHECK(rotLib.addSample("Peace", peace));
    const HandSkeleton rotated = rotateAroundWrist(peace, 1.5707963);
    const PoseMatch rotMatch = rotLib.identify(rotated);
    CHECK(rotMatch.matched);
    CHECK(rotMatch.label == "Peace");
    CHECK(rotMatch.distance < 1e-3f);
}

void testSummaryRemoveAndPersistence() {
    PoseLibrary lib({0.28f, false, true});
    CHECK(lib.addSample("Open Palm", makeOpenHand(0.3f, 0.7f, 0.1f)));
    CHECK(lib.addSample("Open Palm", makeOpenHand(0.4f, 0.7f, 0.11f)));
    CHECK(lib.addSample("Peace", makePeace(0.6f, 0.7f, 0.1f)));

    const auto summary = lib.labelSummary();
    CHECK(summary.size() == 2);
    CHECK(summary[0].first == "Open Palm" && summary[0].second == 2);
    CHECK(summary[1].first == "Peace" && summary[1].second == 1);

    const std::string tmpPath = (std::filesystem::temp_directory_path() / "handtracker_test_poses.db").string();
    std::string err;
    CHECK(lib.saveToFile(tmpPath, &err));

    PoseLibrary loaded({0.28f, false, true});
    CHECK(loaded.loadFromFile(tmpPath, &err));
    CHECK(loaded.sampleCount() == 3);
    const PoseMatch match = loaded.identify(makePeace(0.2f, 0.5f, 0.2f));
    CHECK(match.matched && match.label == "Peace");

    CHECK(loaded.removeLastSample() == "Peace");
    CHECK(loaded.sampleCount() == 2);
    CHECK(loaded.removeLabel("Open Palm") == 2);
    CHECK(loaded.empty());

    // Invalid file handling
    std::ofstream bad(tmpPath);
    bad << "not a valid pose line\n";
    bad.close();
    CHECK(!loaded.loadFromFile(tmpPath, &err));
    std::filesystem::remove(tmpPath);
}

}  // namespace

int main() {
    testSanitizeAndIncomplete();
    testTranslationScaleAndPoseDiscrimination();
    testMirrorAndRotationOptions();
    testSummaryRemoveAndPersistence();
    std::cout << "All pose library unit tests passed.\n";
    return 0;
}
