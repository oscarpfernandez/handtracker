#include "hand_skeleton.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace handtracker {

namespace {

float distanceSq(const Point2D& a, const Point2D& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

bool computeAnchor(const HandSkeleton& hand, Point2D& outAnchor) {
    const auto wrist = hand.joints[static_cast<std::size_t>(JointId::Wrist)];
    if (wrist.valid) {
        outAnchor = wrist.position;
        return true;
    }
    return computeCentroid(hand, outAnchor);
}

HandSkeleton filterConfidence(const HandSkeleton& raw, float minConfidence) {
    HandSkeleton filtered = raw;
    for (auto& joint : filtered.joints) {
        if (!joint.valid || joint.confidence < minConfidence) {
            joint.valid = false;
            joint.confidence = 0.0f;
        }
    }
    return filtered;
}

}  // namespace

bool computeCentroid(const HandSkeleton& hand, Point2D& outCenter) {
    float sumX = 0.0f;
    float sumY = 0.0f;
    std::size_t count = 0;
    for (const auto& joint : hand.joints) {
        if (joint.valid) {
            sumX += joint.position.x;
            sumY += joint.position.y;
            ++count;
        }
    }
    if (count == 0) {
        return false;
    }
    outCenter.x = sumX / static_cast<float>(count);
    outCenter.y = sumY / static_cast<float>(count);
    return true;
}

HandTrackerFilter::HandTrackerFilter(float alpha,
                                     float minConfidence,
                                     float maxMatchDistance,
                                     int maxMissedFrames)
    : alpha_(std::clamp(alpha, 0.05f, 1.0f)),
      minConfidence_(std::clamp(minConfidence, 0.0f, 1.0f)),
      maxMatchDistance_(std::max(0.01f, maxMatchDistance)),
      maxMissedFrames_(std::max(0, maxMissedFrames)) {}

void HandTrackerFilter::setAlpha(float alpha) {
    alpha_ = std::clamp(alpha, 0.05f, 1.0f);
}

void HandTrackerFilter::setMinConfidence(float minConfidence) {
    minConfidence_ = std::clamp(minConfidence, 0.0f, 1.0f);
}

void HandTrackerFilter::reset() {
    tracks_.clear();
}

std::vector<HandSkeleton> HandTrackerFilter::update(const std::vector<HandSkeleton>& detections) {
    for (auto& track : tracks_) {
        track.matchedThisFrame = false;
    }

    const float maxDistSq = maxMatchDistance_ * maxMatchDistance_;

    for (const auto& rawDetection : detections) {
        HandSkeleton det = filterConfidence(rawDetection, minConfidence_);
        Point2D detAnchor{};
        if (!computeAnchor(det, detAnchor)) {
            continue;
        }

        // Greedy nearest-neighbor match against unmatched existing tracks.
        std::size_t bestIdx = tracks_.size();
        float bestDistSq = maxDistSq;
        for (std::size_t i = 0; i < tracks_.size(); ++i) {
            if (tracks_[i].matchedThisFrame) {
                continue;
            }
            const float dSq = distanceSq(tracks_[i].centroid, detAnchor);
            if (dSq <= bestDistSq) {
                bestDistSq = dSq;
                bestIdx = i;
            }
        }

        if (bestIdx < tracks_.size()) {
            Track& track = tracks_[bestIdx];
            track.matchedThisFrame = true;
            track.missedFrames = 0;
            track.centroid = detAnchor;
            if (det.handedness != Handedness::Unknown) {
                track.skeleton.handedness = det.handedness;
            }

            for (std::size_t j = 0; j < kJointCount; ++j) {
                const Joint& incoming = det.joints[j];
                Joint& current = track.skeleton.joints[j];
                if (incoming.valid) {
                    if (current.valid) {
                        current.position.x = alpha_ * incoming.position.x +
                                             (1.0f - alpha_) * current.position.x;
                        current.position.y = alpha_ * incoming.position.y +
                                             (1.0f - alpha_) * current.position.y;
                        current.confidence = incoming.confidence;
                    } else {
                        current = incoming;
                    }
                    current.valid = true;
                } else {
                    current.valid = false;
                    current.confidence = 0.0f;
                }
            }
        } else {
            Track newTrack{};
            newTrack.skeleton = det;
            newTrack.skeleton.trackId = nextTrackId_++;
            newTrack.centroid = detAnchor;
            newTrack.missedFrames = 0;
            newTrack.matchedThisFrame = true;
            tracks_.push_back(newTrack);
        }
    }

    std::vector<HandSkeleton> result;
    result.reserve(tracks_.size());

    auto it = tracks_.begin();
    while (it != tracks_.end()) {
        if (!it->matchedThisFrame) {
            ++it->missedFrames;
            if (it->missedFrames > maxMissedFrames_) {
                it = tracks_.erase(it);
                continue;
            }
        }
        // Only emit tracks seen in this frame so the skeleton stays locked to the live video.
        if (it->matchedThisFrame) {
            result.push_back(it->skeleton);
        }
        ++it;
    }

    return result;
}

}  // namespace handtracker
