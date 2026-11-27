#pragma once

#include "Transform.h"

#include <memory>
#include <vector>

namespace astx
{
// What the tempo network listens to, about 43 frames a second from mono audio at 11,025 Hz: the
// magnitude spectrum of 1024 samples centred on the frame, summed into 40 bands evenly spaced on the mel scale
// from 30 Hz to 5 kHz, and log-compressed. Tempo is in when things happen, not in their exact pitch, so the frames
// are close together and the bands are broad.
class MelFeatures
{
public:
    static constexpr double sampleRate = 11025.0;
    static constexpr int hop = 256;
    static constexpr double framesPerSecond = sampleRate / hop;
    static constexpr int bands = 40;

    // The most samples one push may give.
    void prepare (int maxPush);
    void reset();

    void push (const float* samples, int count) noexcept;

    // The next whole frame, when enough has been pushed for it: writes `bands` numbers and says yes.
    bool next (float* frame) noexcept;

private:
    static constexpr int frameOrder = 10, frameSize = 1 << frameOrder;

    std::unique_ptr<Transform> transform;
    std::vector<float> window, samples, spectrum;

    // Each band's first bin and its weights, which run on from there.
    std::vector<int> bandStart;
    std::vector<std::vector<float>> bandWeights;

    long long firstSample = 0, received = 0, frame = 0;
};
}
