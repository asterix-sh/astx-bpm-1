#pragma once

#include "ConvStack.h"
#include "MelFeatures.h"
#include "Transform.h"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace astx
{
// The ASTX-BPM-1 tempo network. training/train_tempo_network.py trains it and packs its weights. It
// hears twelve seconds of MelFeatures at a time, in three steps:
//
//   pulses   three layers of convolutions turn each frame's bands into a few signals: whatever about the sound
//            marks its beats, which training decided
//   echoes   how alike each signal is to itself moved later by every delay from a twentieth of a second to six
//            seconds, read at delays evenly spaced on a log scale: a beat shows as a peak at its period and at
//            every multiple of it
//   scores   convolutions along the delays give a score to each of 256 tempos from 50 to 250 beats a minute, as
//            evenly spaced on the same log scale
//
// The pulses are made a frame at a time as the frames come in; the echoes and scores are worked out when asked for.
class PulseNetwork
{
public:
    static constexpr int inputs = MelFeatures::bands;
    static constexpr int pulses = 16, width = 48, tempos = 256;

    // How many frames the scores are worked out from.
    static constexpr int window = 512;

    static constexpr std::array<ConvStack::Shape, 3> shapes { { { 16, 3, 5, true }, { 32, 3, 5, true }, { 32, 3, 3, true } } };

    // The delays the echoes are read at, and how many of them are shorter than the fastest tempo's beat:
    // training/train_tempo_network.py works these out (DELAYS, BELOW), and the constructor checks them.
    static constexpr int delays = 740, below = 227;

    // The layers of the scores, each looking twice as far along the delays as the one before, and what they are
    // given beside the echoes: where on the scale each delay is.
    static constexpr int scoreLayers = 7, taps = 5, places = 4;

    // How many floats a whole set of weights is.
    static constexpr size_t weightCount = ConvStack::weightCount (inputs, shapes, pulses) + (size_t) (places * delays)
                                          + (size_t) (width * (pulses + places) * taps + width) + (size_t) ((scoreLayers - 1) * (width * width * taps + width))
                                          + (size_t) (width + 1);

    // The tempo a score is for, in beats a minute; `index` may lie between two scores.
    static double tempoOf (double index) noexcept;

    // The weights as packed: `bytes` that are not a whole set leave the network unready.
    PulseNetwork (const void* weights, size_t bytes);

    bool ready() const noexcept { return ! parameters.empty(); }

    // Forgets what it has heard: as if there had been silence until now.
    void reset() noexcept;

    // One frame of `inputs` features.
    void push (const float* frame) noexcept;

    // The scores for the last twelve seconds: `tempos` of them, the slowest tempo first.
    void score (float* scores) noexcept;

    // The tempo within a fiftieth of `bpm` whose beats, two, three and more apart, best line up with the echoes of
    // everything still remembered (up to twenty-four seconds): the scores are a little under a beat a minute
    // apart, and this is how the answer gets finer than that.
    double refine (double bpm) noexcept;

private:
    // How strong one signal's last `count` frames are at each pitch the transform has: left in `spectrum`.
    void strengths (int pulse, int count, const Transform&) noexcept;

    static constexpr int context = ConvStack::context (shapes);
    static constexpr int heard = window - context;
    static constexpr int longestDelay = 260;

    // The pulses remembered for refining, and how far apart their echoes are looked for: 24 and 12 seconds.
    static constexpr int kept = 1034, reach = kept / 2;

    std::vector<float> parameters;
    ConvStack stack;
    const float* place = nullptr;
    std::array<const float*, scoreLayers> kernels {}, biases {};
    const float* lastWeights = nullptr;
    float lastBias = 0.0f;

    // Each delay in frames: the whole part and what is over.
    std::vector<int> delayLow;
    std::vector<float> delayPart;

    // The pulses so far, [frame][pulse] in a ring, how many have been made from sound since the reset, and what
    // the pulses of silence are.
    std::vector<float> signals;
    std::array<float, pulses> silent {};
    int newest = 0, made = 0;

    std::unique_ptr<Transform> shortTransform, longTransform, fineTransform;
    std::vector<float> spectrum, alike, combined, layerIn, layerOut;
};
}
