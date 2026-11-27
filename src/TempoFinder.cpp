#include "TempoFinder.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace astx
{
namespace
{
// A frame whose bands average under this is silence, or noise about 60 dB down.
constexpr float quietLevel = 0.05f;

// How long what was heard is remembered, in listens (seconds). Longer is steadier, shorter follows a new song
// sooner.
constexpr double fadeListens = 20.0;

// How much higher another tempo's average score must be than the shown one's before it is shown instead.
constexpr double switchMargin = 0.5;

// Scores this many either side of the highest (about 2%) are the same tempo, for telling how sure the answer is.
constexpr int sameTempo = 3;

// How many listens before it is as sure as the scores say.
constexpr int fullListens = 6;

// Music is made at whole tempos far more often than not: an answer this near a whole number is shown as it. One
// further off is left alone, since a sample that was stretched really is at 148.3.
constexpr double wholeWithin = 0.15;

// A tempo under 76 is shown doubled when the network scores twice the tempo nearly as high: within `doubleWithin`
// of the slow one's average score to start with, and until it falls `halveBeyond` behind, so that it does not
// flick between the two. Finished trap and drill at 150 is often heard at 75 with 150 close behind; a slow song
// from older music is heard slow with nothing close. Doubling every slow answer got finished modern songs right and
// cost ten points in a hundred on GTZAN; this keeps most of both (the README has the figures).
constexpr double slowestShown = 76.0, doubleWithin = 2.0, halveBeyond = 3.0;

// Twice a tempo is this many scores on, give or take `sameTempo`.
constexpr int octave = 110;
}

TempoFinder::TempoFinder (const void* weights, size_t bytes) : network (weights, bytes) {}

void TempoFinder::prepare (double rate)
{
    hostRate = rate;
    resampler.prepare (rate, MelFeatures::sampleRate, maxPush);
    resampled.assign ((size_t) resampler.maxOutput(), 0.0f);
    features.prepare (resampler.maxOutput());
    reset();
}

void TempoFinder::reset()
{
    resampler.reset();
    features.reset();
    network.reset();
    sum.fill (0.0);
    weight = 0.0;
    frames = sinceListened = loudFrames = listens = 0;
    shown = -1;
    doubled = false;
    current = {};
    why = ! network.ready() ? State::noNetwork : hostRate < lowestRate ? State::rateTooLow : State::listening;
}

void TempoFinder::push (const float* samples, int count)
{
    if (why == State::noNetwork || why == State::rateTooLow)
        return;

    for (int done = 0; done < count;)
    {
        const auto part = std::min (maxPush, count - done);
        features.push (resampled.data(), resampler.process (samples + done, part, resampled.data()));
        done += part;

        while (features.next (frame.data()))
        {
            network.push (frame.data());
            loudFrames += std::accumulate (frame.begin(), frame.end(), 0.0f) > quietLevel * (float) frame.size();
            ++frames;

            if (++sinceListened >= everyFrames)
            {
                if (frames >= firstFrames)
                    listen();

                sinceListened = loudFrames = 0;
            }
        }
    }
}

// The scores for the last twelve seconds into the average, and the tempo the average is highest for.
void TempoFinder::listen()
{
    if (loudFrames * 2 < everyFrames)
    {
        why = current.heard() ? State::quiet : State::listening;
        return;
    }

    network.score (scores.data());

    // As chances, as the network was trained to give them.
    const auto highest = *std::max_element (scores.begin(), scores.end());
    auto total = 0.0;

    for (const auto score : scores)
        total += std::exp ((double) (score - highest));

    const auto fade = std::exp (-1.0 / fadeListens);

    for (size_t tempo = 0; tempo < sum.size(); ++tempo)
        sum[tempo] = sum[tempo] * fade + (scores[tempo] - highest) - std::log (total);

    weight = weight * fade + 1.0;
    ++listens;

    const auto best = (int) (std::max_element (sum.begin(), sum.end()) - sum.begin());

    if (shown < 0 || (sum[(size_t) best] - sum[(size_t) shown]) / weight > switchMargin)
        shown = best;

    // The highest score's own neighbours say which side of it the tempo lies, when it is the best: the top of the
    // curve through the three.
    auto place = (double) shown;

    if (shown > 0 && shown < PulseNetwork::tempos - 1)
    {
        const auto under = sum[(size_t) shown - 1], top = sum[(size_t) shown], over = sum[(size_t) shown + 1];
        const auto bend = under - 2.0 * top + over;

        if (bend < 0.0 && top >= under && top >= over)
            place += 0.5 * (under - over) / bend;
    }

    auto bpm = network.refine (PulseNetwork::tempoOf (place));

    if (bpm < slowestShown && shown + octave + sameTempo < PulseNetwork::tempos)
    {
        const auto twice = std::max_element (sum.begin() + shown + octave - sameTempo, sum.begin() + shown + octave + sameTempo + 1);
        const auto behind = (sum[(size_t) shown] - *twice) / weight;
        doubled = behind <= (doubled ? halveBeyond : doubleWithin);
    }
    else
    {
        doubled = false;
    }

    if (doubled)
        bpm *= 2.0;

    if (std::abs (bpm - std::round (bpm)) <= wholeWithin)
        bpm = std::round (bpm);

    auto all = 0.0, near = 0.0;

    for (int tempo = 0; tempo < PulseNetwork::tempos; ++tempo)
    {
        const auto chance = std::exp ((sum[(size_t) tempo] - sum[(size_t) shown]) / weight);
        all += chance;

        if (std::abs (tempo - shown) <= sameTempo)
            near += chance;
    }

    const auto confidence = near / all * std::min (1.0, (double) listens / fullListens);
    current = { .bpm = bpm, .confidence = (Confidence) std::max (confidence, 0.001) };
    why = State::found;
}
}
