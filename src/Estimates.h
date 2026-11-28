#pragma once

#include <array>
#include <cstddef>

namespace astx
{
// How sure an answer is: 0 is no answer at all, 1 is certain.
using Confidence = float;

// What the tempo finder believes, in beats a minute.
struct TempoEstimate
{
    double bpm = 0.0;
    Confidence confidence = 0.0f;

    // Twice or half the tempo, when the music could nearly as well be counted that way; 0 when it could not.
    double alternative = 0.0;

    bool heard() const noexcept { return confidence > 0.0f && bpm > 0.0; }
};
}
