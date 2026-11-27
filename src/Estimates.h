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

    bool heard() const noexcept { return confidence > 0.0f && bpm > 0.0; }
};
}
