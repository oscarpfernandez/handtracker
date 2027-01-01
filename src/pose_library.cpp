#include "pose_library.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace handtracker {

namespace {

constexpr const char* kFileHeader = "# handtracker poses v1";
constexpr const char* kRotationTag = "# rotation_invariant=";

float dist2D(const Point2D& a, const Point2D& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

float jointWeight(std::size_t idx) {
    if (idx == static_cast<std::size_t>(JointId::Wrist)) {
        return 0.0f;
    }
    if (isTipJoint(static_cast<JointId>(idx))) {
        return 1.6f;
    }
    // Slightly emphasize middle/distal joints for finger curl distinction.
    switch (static_cast<JointId>(idx)) {
        case JointId::ThumbIP:
        case JointId::IndexDIP:
        case JointId::MiddleDIP:
        case JointId::RingDIP:
        case JointId::LittleDIP:
            return 1.25f;
        default:
            return 1.0f;
    }
}

float descriptorDistanceDirect(const PoseDescriptor& a, const PoseDescriptor& b, bool mirrorB) {
    float weightedSum = 0.0f;
    float weightTotal = 0.0f;
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const float w = jointWeight(i);
        if (w <= 0.0f) {
            continue;
        }
        const Point2D pb = mirrorB ? Point2D{-b.joints[i].x, b.joints[i].y} : b.joints[i];
        weightedSum += w * dist2D(a.joints[i], pb);
        weightTotal += w;
    }
    if (weightTotal <= 0.0f) {
        return std::numeric_limits<float>::infinity();
    }
    return weightedSum / weightTotal;
}

float computePalmScale(const HandSkeleton& hand) {
    const auto& wrist = hand.joints[static_cast<std::size_t>(JointId::Wrist)];
    if (!wrist.valid) {
        return 0.0f;
    }

    float maxRef = 0.0f;
    const std::array<JointId, 4> palmAnchors = {
        JointId::IndexMCP,
        JointId::MiddleMCP,
        JointId::RingMCP,
        JointId::LittleMCP,
    };
    for (JointId id : palmAnchors) {
        const auto& j = hand.joints[static_cast<std::size_t>(id)];
        if (j.valid) {
            maxRef = std::max(maxRef, dist2D(wrist.position, j.position));
        }
    }

    // Fallback to knuckle width if wrist-to-MCP is foreshortened.
    const auto& indexMcp = hand.joints[static_cast<std::size_t>(JointId::IndexMCP)];
    const auto& littleMcp = hand.joints[static_cast<std::size_t>(JointId::LittleMCP)];
    if (indexMcp.valid && littleMcp.valid) {
        maxRef = std::max(maxRef, dist2D(indexMcp.position, littleMcp.position) * 1.15f);
    }

    if (maxRef > 1e-4f) {
        return maxRef;
    }

    // Final fallback: farthest valid joint from wrist.
    for (const auto& j : hand.joints) {
        if (j.valid) {
            maxRef = std::max(maxRef, dist2D(wrist.position, j.position));
        }
    }
    return maxRef;
}

}  // namespace

std::string sanitizePoseLabel(const std::string& raw) {
    std::string cleaned;
    cleaned.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (ch == '\t' || ch == '\r' || ch == '\n') {
            cleaned.push_back(' ');
        } else if (ch >= 32 && ch <= 126) {
            cleaned.push_back(static_cast<char>(ch));
        }
    }
    const auto first = cleaned.find_first_not_of(' ');
    if (first == std::string::npos) {
        return "";
    }
    const auto last = cleaned.find_last_not_of(' ');
    return cleaned.substr(first, last - first + 1);
}

bool extractPoseDescriptor(const HandSkeleton& hand,
                           bool rotationInvariant,
                           PoseDescriptor& outDescriptor) {
    const auto& wrist = hand.joints[static_cast<std::size_t>(JointId::Wrist)];
    if (!wrist.valid) {
        return false;
    }

    std::size_t validCount = 0;
    for (const auto& j : hand.joints) {
        if (j.valid) {
            ++validCount;
        }
    }
    if (validCount < kJointCount) {
        return false;
    }

    const float scale = computePalmScale(hand);
    if (scale <= 1e-5f) {
        return false;
    }

    double cosA = 1.0;
    double sinA = 0.0;
    if (rotationInvariant) {
        const auto& midMcp = hand.joints[static_cast<std::size_t>(JointId::MiddleMCP)];
        const double vx = static_cast<double>(midMcp.position.x - wrist.position.x);
        const double vy = static_cast<double>(midMcp.position.y - wrist.position.y);
        const double len = std::hypot(vx, vy);
        if (len > 1e-5) {
            // Rotate vector (vx, vy) onto upright target (0, -1) in top-left image coords.
            cosA = -vy / len;
            sinA = -vx / len;
        }
    }

    PoseDescriptor desc{};
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const float dx = (hand.joints[i].position.x - wrist.position.x) / scale;
        const float dy = (hand.joints[i].position.y - wrist.position.y) / scale;
        if (rotationInvariant) {
            desc.joints[i].x = static_cast<float>(cosA * dx - sinA * dy);
            desc.joints[i].y = static_cast<float>(sinA * dx + cosA * dy);
        } else {
            desc.joints[i].x = dx;
            desc.joints[i].y = dy;
        }
    }
    desc.joints[static_cast<std::size_t>(JointId::Wrist)] = {0.0f, 0.0f};
    outDescriptor = desc;
    return true;
}

float computePoseDistance(const PoseDescriptor& a,
                          const PoseDescriptor& b,
                          bool mirrorInvariant) {
    const float direct = descriptorDistanceDirect(a, b, false);
    if (!mirrorInvariant) {
        return direct;
    }
    const float mirrored = descriptorDistanceDirect(a, b, true);
    return std::min(direct, mirrored);
}

float distanceToSimilarity(float distance) {
    if (!std::isfinite(distance) || distance < 0.0f) {
        return 0.0f;
    }
    return std::clamp(std::exp(-2.2f * distance), 0.0f, 1.0f);
}

PoseLibrary::PoseLibrary(PoseOptions options)
    : options_(options) {}

void PoseLibrary::setOptions(const PoseOptions& options) {
    options_.maxDistance = std::clamp(options.maxDistance, 0.05f, 1.50f);
    options_.rotationInvariant = options.rotationInvariant;
    options_.mirrorInvariant = options.mirrorInvariant;
}

std::vector<std::pair<std::string, std::size_t>> PoseLibrary::labelSummary() const {
    std::vector<std::pair<std::string, std::size_t>> summary;
    for (const auto& sample : samples_) {
        auto it = std::find_if(summary.begin(), summary.end(),
                               [&](const auto& entry) { return entry.first == sample.label; });
        if (it != summary.end()) {
            ++it->second;
        } else {
            summary.emplace_back(sample.label, 1);
        }
    }
    return summary;
}

bool PoseLibrary::addSample(const std::string& label, const HandSkeleton& hand) {
    const std::string clean = sanitizePoseLabel(label);
    if (clean.empty()) {
        return false;
    }
    PoseDescriptor desc{};
    if (!extractPoseDescriptor(hand, options_.rotationInvariant, desc)) {
        return false;
    }
    samples_.push_back({clean, desc});
    return true;
}

void PoseLibrary::addDescriptor(const std::string& label, const PoseDescriptor& descriptor) {
    const std::string clean = sanitizePoseLabel(label);
    if (clean.empty()) {
        return;
    }
    samples_.push_back({clean, descriptor});
}

std::string PoseLibrary::removeLastSample() {
    if (samples_.empty()) {
        return "";
    }
    std::string label = samples_.back().label;
    samples_.pop_back();
    return label;
}

std::size_t PoseLibrary::removeLabel(const std::string& label) {
    const std::string clean = sanitizePoseLabel(label);
    const std::size_t before = samples_.size();
    samples_.erase(std::remove_if(samples_.begin(), samples_.end(),
                                  [&](const PoseSample& s) { return s.label == clean; }),
                   samples_.end());
    return before - samples_.size();
}

void PoseLibrary::clear() {
    samples_.clear();
}

PoseMatch PoseLibrary::identify(const HandSkeleton& hand) const {
    PoseMatch best{};
    best.distance = std::numeric_limits<float>::infinity();
    if (samples_.empty()) {
        return best;
    }

    PoseDescriptor query{};
    if (!extractPoseDescriptor(hand, options_.rotationInvariant, query)) {
        return best;
    }

    for (const auto& sample : samples_) {
        const float d = computePoseDistance(query, sample.descriptor, options_.mirrorInvariant);
        if (d < best.distance) {
            best.distance = d;
            best.label = sample.label;
        }
    }

    if (std::isfinite(best.distance)) {
        best.similarity = distanceToSimilarity(best.distance);
        best.matched = (best.distance <= options_.maxDistance);
        if (!best.matched) {
            best.label.clear();
        }
    }
    return best;
}

bool PoseLibrary::saveToFile(const std::string& path, std::string* outError) const {
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        if (outError) {
            *outError = "Cannot open pose file for writing: " + path;
        }
        return false;
    }

    out << kFileHeader << "\n"
        << kRotationTag << (options_.rotationInvariant ? "1" : "0") << "\n";
    out << std::fixed << std::setprecision(6);

    for (const auto& sample : samples_) {
        const std::string clean = sanitizePoseLabel(sample.label);
        if (clean.empty()) {
            continue;
        }
        out << "pose " << clean << '\t';
        for (std::size_t i = 0; i < kJointCount; ++i) {
            if (i > 0) {
                out << ' ';
            }
            out << sample.descriptor.joints[i].x << ' ' << sample.descriptor.joints[i].y;
        }
        out << '\n';
    }

    if (!out.good()) {
        if (outError) {
            *outError = "Failed while writing pose file: " + path;
        }
        return false;
    }
    return true;
}

bool PoseLibrary::loadFromFile(const std::string& path, std::string* outError) {
    std::ifstream in(path);
    if (!in.is_open()) {
        if (outError) {
            *outError = "Cannot open pose file for reading: " + path;
        }
        return false;
    }

    std::vector<PoseSample> loaded;
    std::string line;
    std::size_t lineNo = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (line.rfind("pose ", 0) != 0) {
            if (outError) {
                *outError = "Invalid entry at line " + std::to_string(lineNo) + " in " + path;
            }
            return false;
        }
        const std::size_t tabPos = line.find('\t', 5);
        if (tabPos == std::string::npos) {
            if (outError) {
                *outError = "Missing tab separator at line " + std::to_string(lineNo) + " in " + path;
            }
            return false;
        }
        const std::string label = sanitizePoseLabel(line.substr(5, tabPos - 5));
        if (label.empty()) {
            if (outError) {
                *outError = "Empty pose label at line " + std::to_string(lineNo) + " in " + path;
            }
            return false;
        }
        std::istringstream iss(line.substr(tabPos + 1));
        PoseDescriptor desc{};
        for (std::size_t i = 0; i < kJointCount; ++i) {
            if (!(iss >> desc.joints[i].x >> desc.joints[i].y) ||
                !std::isfinite(desc.joints[i].x) ||
                !std::isfinite(desc.joints[i].y)) {
                if (outError) {
                    *outError = "Invalid joint coordinates at line " + std::to_string(lineNo) + " in " + path;
                }
                return false;
            }
        }
        loaded.push_back({label, desc});
    }

    samples_ = std::move(loaded);
    return true;
}

}  // namespace handtracker
