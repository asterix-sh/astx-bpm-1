#include "PulseNetwork.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace astx
{
namespace
{
constexpr double slowest = 50.0, fastest = 250.0;
const double step = std::log (fastest / slowest) / PulseNetwork::tempos;

// Transforms long enough for the frames and the longest delay together, so that the echoes do not wrap round; and
// one `finer` times as long, which gives the echoes between the frames.
constexpr int shortOrder = 10, longOrder = 11, fineOrder = 13;
constexpr int finer = 1 << (fineOrder - longOrder);
}

double PulseNetwork::tempoOf (double index) noexcept
{
    return slowest * std::exp (step * index);
}

PulseNetwork::PulseNetwork (const void* weights, size_t bytes)
{
    if (weights == nullptr || bytes != weightCount * sizeof (float))
        return;

    parameters.resize (weightCount);
    std::memcpy (parameters.data(), weights, bytes);

    const auto* at = parameters.data();
    stack.build (inputs, shapes, pulses, at);
    at += ConvStack::weightCount (inputs, shapes, pulses);
    place = at;
    at += places * delays;

    for (int layer = 0; layer < scoreLayers; ++layer)
    {
        kernels[(size_t) layer] = at;
        at += width * (layer == 0 ? pulses + places : width) * taps;
        biases[(size_t) layer] = at;
        at += width;
    }

    lastWeights = at;
    lastBias = at[width];

    const auto fastestPeriod = 60.0 / tempoOf (tempos - 1) * MelFeatures::framesPerSecond;
    assert (below == (int) std::lround (std::log (fastestPeriod / 2.5) / step));
    assert (delays == below + tempos + (int) std::lround (std::log (longestDelay / (60.0 / slowest * MelFeatures::framesPerSecond)) / step));

    for (int i = 0; i < delays; ++i)
    {
        const auto delay = fastestPeriod * std::exp (step * (i - below));
        delayLow.push_back ((int) delay);
        delayPart.push_back ((float) (delay - (int) delay));
    }

    shortTransform = std::make_unique<Transform> (shortOrder);
    longTransform = std::make_unique<Transform> (longOrder);
    fineTransform = std::make_unique<Transform> (fineOrder);
    assert (heard + longestDelay + 2 <= shortTransform->size() && kept + reach + 2 <= longTransform->size());

    signals.assign ((size_t) (kept * pulses), 0.0f);
    spectrum.assign ((size_t) (2 * fineTransform->size()), 0.0f);
    alike.assign ((size_t) (pulses * (longestDelay + 2)), 0.0f);
    combined.assign ((size_t) (finer * (reach + 2)), 0.0f);
    layerIn.assign ((size_t) (std::max (width, pulses + places) * delays), 0.0f);
    layerOut.assign ((size_t) (width * delays), 0.0f);

    // What the pulses are when nothing is playing.
    const std::array<float, inputs> nothing {};

    for (int i = 0; i <= context; ++i)
        stack.push (nothing.data(), silent.data());

    reset();
}

void PulseNetwork::reset() noexcept
{
    if (! ready())
        return;

    // Silence up to now: the pulses of silence remembered, and the layers holding silent frames, so that the first
    // sound is heard coming out of silence as it was in training.
    stack.reset();
    const std::array<float, inputs> nothing {};
    std::array<float, pulses> unused;

    for (int i = 0; i < context; ++i)
        stack.push (nothing.data(), unused.data());

    for (int frame = 0; frame < kept; ++frame)
        std::copy (silent.begin(), silent.end(), signals.begin() + frame * pulses);

    newest = made = 0;
}

void PulseNetwork::push (const float* frame) noexcept
{
    const auto next = (newest + 1) % kept;

    if (stack.push (frame, signals.data() + next * pulses))
    {
        newest = next;
        made = std::min (made + 1, kept);
    }
}

void PulseNetwork::strengths (int pulse, int count, const Transform& transform) noexcept
{
    const auto size = transform.size();
    const auto oldest = (newest - count + 1 + kept) % kept;
    auto mean = 0.0;

    for (int t = 0; t < count; ++t)
        mean += signals[(size_t) (((oldest + t) % kept) * pulses + pulse)];

    mean /= count;

    for (int t = 0; t < count; ++t)
        spectrum[(size_t) t] = signals[(size_t) (((oldest + t) % kept) * pulses + pulse)] - (float) mean;

    std::fill (spectrum.begin() + count, spectrum.begin() + 2 * size, 0.0f);
    transform.forward (spectrum.data());

    for (int bin = 0; bin <= size / 2; ++bin)
    {
        const auto re = spectrum[(size_t) (2 * bin)], im = spectrum[(size_t) (2 * bin + 1)];
        spectrum[(size_t) (2 * bin)] = re * re + im * im;
        spectrum[(size_t) (2 * bin + 1)] = 0.0f;
    }
}

void PulseNetwork::score (float* scores) noexcept
{
    for (int pulse = 0; pulse < pulses; ++pulse)
    {
        // A signal's strength at each pitch, turned back, is how alike it is to itself at each delay. Fewer frames
        // overlap at a longer delay: each delay is the average over the ones that do, as a share of the signal's
        // own strength.
        strengths (pulse, heard, *shortTransform);
        shortTransform->inverse (spectrum.data());

        auto* from = alike.data() + pulse * (longestDelay + 2);
        const auto whole = spectrum[0] / (float) heard + 1.0e-6f;

        for (int delay = 0; delay < longestDelay + 2; ++delay)
            from[delay] = spectrum[(size_t) delay] / (float) (heard - delay) / whole;

        for (int i = 0; i < delays; ++i)
            layerIn[(size_t) (pulse * delays + i)] = (1.0f - delayPart[(size_t) i]) * from[delayLow[(size_t) i]] + delayPart[(size_t) i] * from[delayLow[(size_t) i] + 1];
    }

    std::copy (place, place + places * delays, layerIn.begin() + pulses * delays);
    auto maps = pulses + places;

    for (int layer = 0; layer < scoreLayers; ++layer)
    {
        const auto spread = 1 << layer;
        const auto* kernel = kernels[(size_t) layer];

        for (int out = 0; out < width; ++out)
        {
            auto* made = layerOut.data() + out * delays;
            std::fill (made, made + delays, biases[(size_t) layer][out]);

            for (int in = 0; in < maps; ++in)
            {
                const auto* from = layerIn.data() + in * delays;

                // Past either end of the delays there is nothing, as in training.
                for (int tap = 0; tap < taps; ++tap)
                {
                    const auto weight = *kernel++;
                    const auto shift = (tap - taps / 2) * spread;
                    const auto first = std::max (0, -shift), last = std::min (delays, delays - shift);

                    for (auto i = first; i < last; ++i)
                        made[i] += weight * from[i + shift];
                }
            }

            for (int i = 0; i < delays; ++i)
                made[i] = std::max (0.0f, made[i]);
        }

        std::swap (layerIn, layerOut);
        maps = width;
    }

    // A slower tempo's beat is a longer delay, so the tempos run back along the delays.
    for (int tempo = 0; tempo < tempos; ++tempo)
    {
        const auto delay = below + tempos - 1 - tempo;
        auto sum = lastBias;

        for (int map = 0; map < width; ++map)
            sum += lastWeights[map] * layerIn[(size_t) (map * delays + delay)];

        scores[tempo] = sum;
    }
}

double PulseNetwork::refine (double bpm) noexcept
{
    const auto count = made;
    const auto farthest = std::min (count / 2, reach);
    const auto period = 60.0 / bpm * MelFeatures::framesPerSecond;
    constexpr auto within = 0.02;
    const auto multiples = (int) (farthest / (period * (1.0 + within)));

    if (multiples < 2)
        return bpm;

    std::fill (combined.begin(), combined.end(), 0.0f);

    for (int pulse = 0; pulse < pulses; ++pulse)
    {
        // As for the scores, but turned back with a longer transform, the pitches it has and the signal has not
        // left empty: that gives the echoes at delays between the frames, which is where an exact tempo's beats fall.
        strengths (pulse, count, *longTransform);
        std::fill (spectrum.begin() + longTransform->size() + 2, spectrum.begin() + 2 * fineTransform->size(), 0.0f);
        fineTransform->inverse (spectrum.data());

        const auto whole = spectrum[0] / (float) count + 1.0e-6f;

        for (int delay = 0; delay < finer * (farthest + 2); ++delay)
            combined[(size_t) delay] += spectrum[(size_t) delay] / ((float) count - (float) delay / finer) / whole;
    }

    constexpr auto tries = 401;
    auto best = period, most = -1.0e30;

    for (int i = 0; i < tries; ++i)
    {
        const auto tried = period * std::exp (within * (2.0 * i / (tries - 1) - 1.0));
        auto total = 0.0;

        for (int multiple = 1; multiple <= multiples; ++multiple)
        {
            const auto delay = tried * multiple * finer;
            const auto low = (int) delay;
            total += (1.0 - (delay - low)) * combined[(size_t) low] + (delay - low) * combined[(size_t) low + 1];
        }

        if (total > most)
        {
            most = total;
            best = tried;
        }
    }

    return 60.0 / best * MelFeatures::framesPerSecond;
}
}
