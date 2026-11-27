#pragma once

#include "Estimates.h"
#include "MelFeatures.h"
#include "PulseNetwork.h"
#include "Resampler.h"

#include <array>
#include <vector>

namespace astx
{
// Listens to a mono signal and says its tempo, a block at a time. Nothing is allocated after prepare, so it can
// run live; in a plugin, run it on a thread of its own and not the audio thread.
//
// The audio goes to 11,025 Hz and into the network's features, about 43 frames a second. Once a second, from four
// seconds in, the network scores every tempo for the last twelve seconds; the scores are averaged over about the
// last twenty seconds, and the tempo with the highest average is made exact against everything still remembered.
// One under 76 is shown doubled when twice the tempo scores nearly as high.
class TempoFinder
{
public:
    // Why the tempo is what it is.
    enum class State
    {
        listening, // not yet heard enough
        rateTooLow, // the host's rate is under 11,025 Hz
        noNetwork, // the built-in weights did not load
        quiet, // nothing playing now; the answer before stands
        found
    };

    // The network's packed weights (see PulseNetwork).
    TempoFinder (const void* weights, size_t bytes);

    // Before the first push, and whenever the sample rate changes. Everything it needs is sized here.
    void prepare (double sampleRate);

    // Forgets everything heard, as when the user asks it to listen afresh.
    void reset();

    void push (const float* samples, int count);

    // The tempo as it stands, or one with no confidence until it has an answer.
    TempoEstimate estimate() const { return current; }
    State state() const { return why; }

private:
    void listen();

    static constexpr double lowestRate = 11025.0;
    static constexpr int maxPush = 1024;

    // Frames between one listen and the next, and how many before the first: a second, and four.
    static constexpr int everyFrames = 43, firstFrames = 172;

    double hostRate = 48000.0;

    Resampler resampler;
    MelFeatures features;
    PulseNetwork network;
    std::vector<float> resampled;
    std::array<float, MelFeatures::bands> frame {};
    std::array<float, PulseNetwork::tempos> scores {};

    // The scores so far as chances, older ones faded, and how many listens' worth that is.
    std::array<double, PulseNetwork::tempos> sum {};
    double weight = 0.0;
    int frames = 0, sinceListened = 0, loudFrames = 0, listens = 0;

    // The score the shown tempo belongs to, or -1 before there is one.
    int shown = -1;
    bool doubled = false;
    TempoEstimate current;
    State why = State::listening;
};
}
