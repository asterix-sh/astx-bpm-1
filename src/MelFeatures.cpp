#include "MelFeatures.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>

namespace astx
{
namespace
{
constexpr double lowestHz = 30.0, highestHz = 5000.0;

double melOf (double hz) { return 2595.0 * std::log10 (1.0 + hz / 700.0); }
double hzOf (double mel) { return 700.0 * (std::pow (10.0, mel / 2595.0) - 1.0); }
}

void MelFeatures::prepare (int maxPush)
{
    transform = std::make_unique<Transform> (frameOrder);
    window.resize ((size_t) frameSize);

    for (int i = 0; i < frameSize; ++i)
        window[(size_t) i] = (float) (0.5 - 0.5 * std::cos (2.0 * std::numbers::pi * i / (frameSize - 1)));

    // A triangle round each band's centre, reaching to its neighbours' centres and never less than a bin, so that
    // every band reads something.
    const auto binHz = sampleRate / frameSize;
    const auto lowest = melOf (lowestHz), step = (melOf (highestHz) - lowest) / (bands + 1);
    bandStart.clear();
    bandWeights.clear();

    for (int band = 0; band < bands; ++band)
    {
        const auto centre = hzOf (lowest + step * (band + 1)) / binHz;
        const auto below = std::max (1.0, centre - hzOf (lowest + step * band) / binHz);
        const auto above = std::max (1.0, hzOf (lowest + step * (band + 2)) / binHz - centre);
        const auto first = std::max (1, (int) std::ceil (centre - below));
        const auto last = std::min (frameSize / 2 - 1, (int) std::floor (centre + above));

        std::vector<float> weights;
        auto total = 0.0;

        for (auto bin = first; bin <= last; ++bin)
        {
            const auto weight = std::max (0.0, 1.0 - (bin < centre ? (centre - bin) / below : (bin - centre) / above));
            weights.push_back ((float) weight);
            total += weight;
        }

        assert (total > 0.0);

        for (auto& weight : weights)
            weight = (float) (weight / total);

        bandStart.push_back (first);
        bandWeights.push_back (std::move (weights));
    }

    samples.assign ((size_t) (frameSize + hop + maxPush), 0.0f);
    spectrum.assign ((size_t) (2 * frameSize), 0.0f);
    reset();
}

void MelFeatures::reset()
{
    std::fill (samples.begin(), samples.end(), 0.0f);
    firstSample = received = frame = 0;
}

void MelFeatures::push (const float* input, int count) noexcept
{
    // Only the window's reach behind the next frame is still needed.
    const auto needed = std::max (0LL, frame * hop - frameSize / 2);

    if (needed > firstSample)
    {
        const auto held = received - firstSample;
        const auto spent = std::min (needed - firstSample, held);
        std::copy (samples.begin() + (long) spent, samples.begin() + (long) held, samples.begin());
        firstSample += spent;
    }

    assert ((size_t) (received - firstSample + count) <= samples.size());
    std::copy (input, input + count, samples.begin() + (long) (received - firstSample));
    received += count;
}

bool MelFeatures::next (float* out) noexcept
{
    const auto centre = frame * hop;

    if (received < centre + frameSize / 2)
        return false;

    const auto start = centre - frameSize / 2;

    for (int i = 0; i < frameSize; ++i)
    {
        const auto at = start + i;
        spectrum[(size_t) i] = (at < 0 ? 0.0f : samples[(size_t) (at - firstSample)]) * window[(size_t) i];
    }

    transform->forward (spectrum.data());

    for (size_t band = 0; band < bandStart.size(); ++band)
    {
        auto bin = bandStart[band];
        auto sum = 0.0f;

        for (const auto weight : bandWeights[band])
        {
            const auto re = spectrum[(size_t) (2 * bin)], im = spectrum[(size_t) (2 * bin + 1)];
            sum += weight * std::sqrt (re * re + im * im);
            ++bin;
        }

        out[band] = std::log1p (sum);
    }

    ++frame;
    return true;
}
}
