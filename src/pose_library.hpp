#pragma once

#include "hand_skeleton.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace handtracker {

struct PoseOptions {
    float maxDistance = 0.28f;       // Maximum weighted mean joint distance for a valid match
    bool rotationInvariant = false;  // If true, aligns Wrist->MiddleMCP upright before comparing
    bool mirrorInvariant = true;     // If true, matches either left or right hand equivalents
};

struct PoseDescriptor {
    // 21 normalized 2D joints relative to wrist (index 0 is always 0, 0).
    std::array<Point2D, kJointCount> joints{};
};

struct PoseSample {
    std::string label;
    PoseDescriptor descriptor{};
};

struct PoseMatch {
    std::string label;
    float distance = 0.0f;    // Weighted normalized joint distance (0 = exact match)
    float similarity = 0.0f;  // Intuitive score in [0, 1] (1 = exact match)
    bool matched = false;
};

// Extracts a translation- and scale-invariant descriptor from a valid HandSkeleton.
// Returns false if too few anchor joints are valid or palm scale is degenerate.
bool extractPoseDescriptor(const HandSkeleton& hand,
                           bool rotationInvariant,
                           PoseDescriptor& outDescriptor);

// Weighted mean Euclidean distance between two normalized descriptors.
float computePoseDistance(const PoseDescriptor& a,
                          const PoseDescriptor& b,
                          bool mirrorInvariant = true);

// Converts a normalized joint distance into an intuitive [0, 1] similarity score.
float distanceToSimilarity(float distance);

// Stores labeled hand pose samples, persists them to a plain-text file, and
// identifies incoming skeletons via nearest-neighbor matching.
class PoseLibrary {
public:
    explicit PoseLibrary(PoseOptions options = {});

    void setOptions(const PoseOptions& options);
    const PoseOptions& options() const { return options_; }

    bool empty() const { return samples_.empty(); }
    std::size_t sampleCount() const { return samples_.size(); }
    const std::vector<PoseSample>& samples() const { return samples_; }

    // Returns unique labels with their sample counts, preserving first-seen order.
    std::vector<std::pair<std::string, std::size_t>> labelSummary() const;

    // Adds a labeled sample from a live HandSkeleton (returns false if skeleton is incomplete).
    bool addSample(const std::string& label, const HandSkeleton& hand);

    // Adds a pre-normalized sample directly.
    void addDescriptor(const std::string& label, const PoseDescriptor& descriptor);

    // Removes the most recently added sample. Returns its label, or empty if library is empty.
    std::string removeLastSample();

    // Removes all samples matching label. Returns number of removed samples.
    std::size_t removeLabel(const std::string& label);

    void clear();

    // Matches a live HandSkeleton against all saved samples.
    PoseMatch identify(const HandSkeleton& hand) const;

    // Plain-text persistence (human-readable, zero external dependencies).
    bool saveToFile(const std::string& path, std::string* outError = nullptr) const;
    bool loadFromFile(const std::string& path, std::string* outError = nullptr);

private:
    PoseOptions options_;
    std::vector<PoseSample> samples_;
};

// Sanitizes a user-supplied pose label (trims whitespace, replaces tabs/newlines).
std::string sanitizePoseLabel(const std::string& raw);

}  // namespace handtracker
