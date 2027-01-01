#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace handtracker {

enum class JointId : std::size_t {
    Wrist = 0,

    ThumbCMC,
    ThumbMP,
    ThumbIP,
    ThumbTip,

    IndexMCP,
    IndexPIP,
    IndexDIP,
    IndexTip,

    MiddleMCP,
    MiddlePIP,
    MiddleDIP,
    MiddleTip,

    RingMCP,
    RingPIP,
    RingDIP,
    RingTip,

    LittleMCP,
    LittlePIP,
    LittleDIP,
    LittleTip,

    Count
};

constexpr std::size_t kJointCount = static_cast<std::size_t>(JointId::Count);

enum class FingerGroup {
    Palm,
    Thumb,
    Index,
    Middle,
    Ring,
    Little,
};

enum class Handedness {
    Unknown,
    Left,
    Right,
};

struct Point2D {
    float x = 0.0f;  // Normalized [0, 1], origin top-left
    float y = 0.0f;
};

struct Joint {
    Point2D position{};
    float confidence = 0.0f;
    bool valid = false;
};

struct Bone {
    JointId from;
    JointId to;
    FingerGroup group;
    bool isPhalange;  // True for finger phalange/thumb segments, false for palm/metacarpal guides
};

struct HandSkeleton {
    std::array<Joint, kJointCount> joints{};
    Handedness handedness = Handedness::Unknown;
    int trackId = -1;
};

constexpr std::array<Bone, 23> kHandBones = {{
    // Thumb
    {JointId::Wrist, JointId::ThumbCMC, FingerGroup::Thumb, false},
    {JointId::ThumbCMC, JointId::ThumbMP, FingerGroup::Thumb, true},
    {JointId::ThumbMP, JointId::ThumbIP, FingerGroup::Thumb, true},
    {JointId::ThumbIP, JointId::ThumbTip, FingerGroup::Thumb, true},

    // Index
    {JointId::Wrist, JointId::IndexMCP, FingerGroup::Index, false},
    {JointId::IndexMCP, JointId::IndexPIP, FingerGroup::Index, true},
    {JointId::IndexPIP, JointId::IndexDIP, FingerGroup::Index, true},
    {JointId::IndexDIP, JointId::IndexTip, FingerGroup::Index, true},

    // Middle
    {JointId::Wrist, JointId::MiddleMCP, FingerGroup::Middle, false},
    {JointId::MiddleMCP, JointId::MiddlePIP, FingerGroup::Middle, true},
    {JointId::MiddlePIP, JointId::MiddleDIP, FingerGroup::Middle, true},
    {JointId::MiddleDIP, JointId::MiddleTip, FingerGroup::Middle, true},

    // Ring
    {JointId::Wrist, JointId::RingMCP, FingerGroup::Ring, false},
    {JointId::RingMCP, JointId::RingPIP, FingerGroup::Ring, true},
    {JointId::RingPIP, JointId::RingDIP, FingerGroup::Ring, true},
    {JointId::RingDIP, JointId::RingTip, FingerGroup::Ring, true},

    // Little
    {JointId::Wrist, JointId::LittleMCP, FingerGroup::Little, false},
    {JointId::LittleMCP, JointId::LittlePIP, FingerGroup::Little, true},
    {JointId::LittlePIP, JointId::LittleDIP, FingerGroup::Little, true},
    {JointId::LittleDIP, JointId::LittleTip, FingerGroup::Little, true},

    // Knuckle / palm arch bridge
    {JointId::IndexMCP, JointId::MiddleMCP, FingerGroup::Palm, false},
    {JointId::MiddleMCP, JointId::RingMCP, FingerGroup::Palm, false},
    {JointId::RingMCP, JointId::LittleMCP, FingerGroup::Palm, false},
}};

constexpr std::string_view jointName(JointId id) {
    switch (id) {
        case JointId::Wrist: return "WRIST";
        case JointId::ThumbCMC: return "T-CMC";
        case JointId::ThumbMP: return "T-MP";
        case JointId::ThumbIP: return "T-IP";
        case JointId::ThumbTip: return "T-TIP";
        case JointId::IndexMCP: return "I-MCP";
        case JointId::IndexPIP: return "I-PIP";
        case JointId::IndexDIP: return "I-DIP";
        case JointId::IndexTip: return "I-TIP";
        case JointId::MiddleMCP: return "M-MCP";
        case JointId::MiddlePIP: return "M-PIP";
        case JointId::MiddleDIP: return "M-DIP";
        case JointId::MiddleTip: return "M-TIP";
        case JointId::RingMCP: return "R-MCP";
        case JointId::RingPIP: return "R-PIP";
        case JointId::RingDIP: return "R-DIP";
        case JointId::RingTip: return "R-TIP";
        case JointId::LittleMCP: return "L-MCP";
        case JointId::LittlePIP: return "L-PIP";
        case JointId::LittleDIP: return "L-DIP";
        case JointId::LittleTip: return "L-TIP";
        case JointId::Count: break;
    }
    return "";
}

constexpr bool isTipJoint(JointId id) {
    return id == JointId::ThumbTip ||
           id == JointId::IndexTip ||
           id == JointId::MiddleTip ||
           id == JointId::RingTip ||
           id == JointId::LittleTip;
}

constexpr std::string_view handednessName(Handedness handedness) {
    switch (handedness) {
        case Handedness::Left: return "Left";
        case Handedness::Right: return "Right";
        case Handedness::Unknown: break;
    }
    return "Hand";
}

// Computes the centroid of all valid joints (or returns false if none are valid).
bool computeCentroid(const HandSkeleton& hand, Point2D& outCenter);

// Associates detections across frames and applies exponential moving average (EMA)
// smoothing to reduce jitter while preserving responsiveness.
class HandTrackerFilter {
public:
    explicit HandTrackerFilter(float alpha = 0.45f,
                               float minConfidence = 0.30f,
                               float maxMatchDistance = 0.25f,
                               int maxMissedFrames = 4);

    void setAlpha(float alpha);
    float alpha() const { return alpha_; }

    void setMinConfidence(float minConfidence);
    float minConfidence() const { return minConfidence_; }

    void reset();

    // Updates internal tracks from raw detections and returns smoothed active skeletons.
    std::vector<HandSkeleton> update(const std::vector<HandSkeleton>& detections);

private:
    struct Track {
        HandSkeleton skeleton{};
        Point2D centroid{};
        int missedFrames = 0;
        bool matchedThisFrame = false;
    };

    float alpha_;
    float minConfidence_;
    float maxMatchDistance_;
    int maxMissedFrames_;
    int nextTrackId_ = 1;
    std::vector<Track> tracks_;
};

}  // namespace handtracker
