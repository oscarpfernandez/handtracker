#include "hand_skeleton.hpp"

#include <cmath>
#include <cstdlib>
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

bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

HandSkeleton makeHand(float wristX, float wristY, float confidence = 0.9f, Handedness h = Handedness::Right) {
    HandSkeleton hand{};
    hand.handedness = h;
    for (std::size_t i = 0; i < kJointCount; ++i) {
        hand.joints[i].position = {
            wristX + static_cast<float>(i) * 0.005f,
            wristY + static_cast<float>(i) * 0.01f,
        };
        hand.joints[i].confidence = confidence;
        hand.joints[i].valid = true;
    }
    return hand;
}

void testSkeletonTopology() {
    static_assert(kJointCount == 21, "Expected 21 anatomical hand joints");
    static_assert(kHandBones.size() == 23, "Expected 20 finger/wrist bones + 3 palm arch bones");

    std::size_t phalangeCount = 0;
    for (const auto& bone : kHandBones) {
        CHECK(static_cast<std::size_t>(bone.from) < kJointCount);
        CHECK(static_cast<std::size_t>(bone.to) < kJointCount);
        CHECK(bone.from != bone.to);
        if (bone.isPhalange) {
            ++phalangeCount;
        }
    }
    CHECK(phalangeCount == 15);

    for (std::size_t i = 0; i < kJointCount; ++i) {
        CHECK(!jointName(static_cast<JointId>(i)).empty());
    }
}

void testConfidenceFiltering() {
    HandTrackerFilter filter(0.5f, 0.4f);
    HandSkeleton hand = makeHand(0.5f, 0.5f, 0.8f);
    hand.joints[static_cast<std::size_t>(JointId::IndexTip)].confidence = 0.2f;

    auto out = filter.update({hand});
    CHECK(out.size() == 1);
    CHECK(out[0].joints[static_cast<std::size_t>(JointId::Wrist)].valid);
    CHECK(!out[0].joints[static_cast<std::size_t>(JointId::IndexTip)].valid);
}

void testEmaSmoothingAndTrackPersistence() {
    HandTrackerFilter filter(0.5f, 0.3f, 0.25f, 2);

    auto frame1 = filter.update({makeHand(0.2f, 0.3f)});
    CHECK(frame1.size() == 1);
    const int trackId = frame1[0].trackId;
    CHECK(approx(frame1[0].joints[0].position.x, 0.2f));
    CHECK(approx(frame1[0].joints[0].position.y, 0.3f));

    auto frame2 = filter.update({makeHand(0.3f, 0.5f)});
    CHECK(frame2.size() == 1);
    CHECK(frame2[0].trackId == trackId);
    CHECK(approx(frame2[0].joints[0].position.x, 0.25f));
    CHECK(approx(frame2[0].joints[0].position.y, 0.4f));

    // One missed frame emits nothing, but retains the track ID.
    auto frame3 = filter.update({});
    CHECK(frame3.empty());
    auto frame4 = filter.update({makeHand(0.3f, 0.5f)});
    CHECK(frame4.size() == 1);
    CHECK(frame4[0].trackId == trackId);

    // Exceeding maxMissedFrames evicts the track and assigns a new ID next time.
    CHECK(filter.update({}).empty());
    CHECK(filter.update({}).empty());
    CHECK(filter.update({}).empty());
    auto frameAfterReset = filter.update({makeHand(0.3f, 0.5f)});
    CHECK(frameAfterReset.size() == 1);
    CHECK(frameAfterReset[0].trackId != trackId);
}

void testTwoHandAssociation() {
    HandTrackerFilter filter(1.0f, 0.3f, 0.25f, 2);
    auto left = makeHand(0.2f, 0.2f, 0.9f, Handedness::Left);
    auto right = makeHand(0.8f, 0.2f, 0.9f, Handedness::Right);

    auto initial = filter.update({left, right});
    CHECK(initial.size() == 2);
    const int leftId = initial[0].trackId;
    const int rightId = initial[1].trackId;
    CHECK(leftId != rightId);

    // Reverse input order; nearest-neighbor association should preserve track IDs.
    auto swapped = filter.update({
        makeHand(0.82f, 0.22f, 0.9f, Handedness::Right),
        makeHand(0.19f, 0.21f, 0.9f, Handedness::Left),
    });
    CHECK(swapped.size() == 2);
    for (const auto& h : swapped) {
        if (h.handedness == Handedness::Left) {
            CHECK(h.trackId == leftId);
        } else {
            CHECK(h.trackId == rightId);
        }
    }
}

}  // namespace

int main() {
    testSkeletonTopology();
    testConfidenceFiltering();
    testEmaSmoothingAndTrackPersistence();
    testTwoHandAssociation();
    std::cout << "All hand skeleton unit tests passed.\n";
    return 0;
}
