#include "crisperwhisper.h"
#include "longform.h"
#include "word_timing.h"

#include <cassert>
#include <cmath>
#include <string>
#include <vector>

int main() {
    using crisperwhisper::normalize_transcript_whitespace;

    assert(normalize_transcript_whitespace("") == "");
    assert(normalize_transcript_whitespace("  hello   world \n") == "hello world");
    assert(
        normalize_transcript_whitespace("[UM]  so,  yes") ==
        "[UM] so, yes"
    );
    assert(std::string(crisperwhisper::mode_name(
        crisperwhisper::Mode::Verbatim
    )) == "verbatim");
    assert(std::string(crisperwhisper::mode_name(
        crisperwhisper::Mode::Intended
    )) == "intended");
    assert(std::string(crisperwhisper::mode_name(
        crisperwhisper::Mode::Verbatimize
    )) == "verbatimize");

    constexpr int frames = 20;
    constexpr int mel_frames = frames * 2;
    constexpr int mel_bins = 2;
    const std::vector<int> token_ids = {100, 220, 101};
    const std::vector<std::string> pieces = {
        " hello", " ", " world",
    };
    std::vector<float> attention(
        token_ids.size() * frames, 0.001F
    );
    for (int frame = 0; frame < frames; ++frame) {
        const auto gaussian = [frame](const double center) {
            const double distance =
                static_cast<double>(frame) - center;
            return static_cast<float>(
                std::exp(-(distance * distance) / 3.0)
            );
        };
        attention[static_cast<std::size_t>(frame)] =
            gaussian(4.0);
        attention[
            static_cast<std::size_t>(frames + frame)
        ] = gaussian(9.0);
        attention[
            static_cast<std::size_t>(2 * frames + frame)
        ] = gaussian(14.0);
    }
    std::vector<float> mel(
        static_cast<std::size_t>(mel_bins * mel_frames), -1.0F
    );
    for (int bin = 0; bin < mel_bins; ++bin) {
        for (int frame = 4; frame <= 32; ++frame) {
            mel[
                static_cast<std::size_t>(bin * mel_frames + frame)
            ] = -0.2F;
        }
    }

    const auto aligned =
        crisperwhisper::detail::extract_word_timings(
            token_ids,
            pieces,
            attention,
            frames,
            mel,
            mel_bins,
            mel_frames
        );
    assert(aligned.size() == 2);
    assert(aligned[0].word == "hello");
    assert(aligned[1].word == "world");
    assert(aligned[0].start_seconds.has_value());
    assert(aligned[0].end_seconds.has_value());
    assert(aligned[1].start_seconds.has_value());
    assert(aligned[1].end_seconds.has_value());
    assert(
        *aligned[0].start_seconds <= *aligned[0].end_seconds
    );
    assert(
        *aligned[0].end_seconds <= *aligned[1].start_seconds
    );

    crisperwhisper::TranscriptionOptions default_options;
    assert(!default_options.word_timestamps);
    assert(
        default_options.longform_strategy ==
        crisperwhisper::LongformStrategy::Continuation
    );

    const auto lcs =
        crisperwhisper::detail::longest_common_contiguous_words(
            {"ask", "not", "what", "your", "country"},
            {"WHAT", "your", "country", "can", "do"}
        );
    assert(lcs.start_left == 2);
    assert(lcs.start_right == 0);
    assert(lcs.length == 3);

    std::vector<std::string> word_stitch = {
        "copy1", "ask", "not", "what", "your", "country",
    };
    const auto stitched = crisperwhisper::detail::stitch_words(
        word_stitch,
        {"what", "your", "country", "copy2", "ask", "not"},
        4.0
    );
    assert(stitched.lcs_length == 3);
    assert(stitched.lcs_words == "what your country");
    assert(word_stitch == std::vector<std::string>({
        "copy1", "ask", "not", "what", "your", "country",
        "copy2", "ask", "not",
    }));

    // Aligned-word stitching must not use a coincidental repeated word at a
    // different absolute time as the seam.  This reproduces the failure mode
    // seen with chunked-lcs where an early "on" was matched to another "on"
    // near the next 30-second window and valid speech was deleted.
    std::vector<crisperwhisper::detail::AlignedWord> timed_left = {
        {"getting", 9.50, 9.90},
        {"on", 9.90, 9.94},
        {"the", 9.94, 10.10},
        {"train?", 10.10, 10.56},
        {"He", 14.36, 14.52},
        {"is", 14.52, 14.72},
        {"rock", 14.72, 14.86},
        {"hard.", 14.86, 15.00},
    };
    const auto no_false_seam =
        crisperwhisper::detail::stitch_aligned_words(
            timed_left,
            {
                {"Straight", 26.02, 26.18},
                {"on", 29.96, 30.28},
                {"in.", 30.28, 30.66},
            },
            4.0
        );
    assert(no_false_seam.lcs_length == 0);
    assert(timed_left.size() == 11);
    assert(timed_left[7].word == "hard.");
    assert(timed_left[8].word == "Straight");

    // A genuine duplicate seam at nearly the same absolute timestamps still
    // stitches exactly once.
    std::vector<crisperwhisper::detail::AlignedWord> timed_overlap = {
        {"before", 27.10, 27.30},
        {"ask", 28.00, 28.20},
        {"not", 28.20, 28.40},
        {"what", 28.40, 28.60},
    };
    const auto true_seam =
        crisperwhisper::detail::stitch_aligned_words(
            timed_overlap,
            {
                {"ask", 28.04, 28.22},
                {"not", 28.22, 28.42},
                {"what", 28.42, 28.62},
                {"next", 28.70, 28.90},
            },
            4.0
        );
    assert(true_seam.lcs_length == 3);
    assert(timed_overlap.size() == 5);
    assert(timed_overlap[0].word == "before");
    assert(timed_overlap[4].word == "next");

    const auto token_stitch =
        crisperwhisper::detail::merge_token_sequences({
            {10, 11, 12, 13},
            {12, 13, 14, 15},
        });
    assert(token_stitch.size() == 6);
    assert(token_stitch[0].token == 10);
    assert(token_stitch[4].token == 14);
    assert(token_stitch[4].chunk_index == 1);
    assert(token_stitch[4].original_index == 2);

    assert(
        crisperwhisper::detail::duplicate_prefix_words(
            {"before", "we", "love", "speech"},
            {"old", "we,", "love", "speech", "today"},
            5
        ) == 4
    );
    assert(
        crisperwhisper::detail::duplicate_prefix_words(
            {"the"}, {"the"}, 1
        ) == 0
    );
    assert(
        crisperwhisper::detail::duplicate_prefix_words(
            {"country."}, {"country"}, 1
        ) == 1
    );
    const std::vector<crisperwhisper::detail::AlignedWord>
        repeated_seam = {
            {"Americans,", 0.04, 0.08},
            {"ask", 0.12, 0.24},
            {"not", 0.26, 0.34},
            {"Americans", 12.0, 12.1},
        };
    assert(
        crisperwhisper::detail::timestamp_duplicate_prefix_words(
            repeated_seam,
            repeated_seam.size(),
            26.0,
            "Americans",
            26.08
        ) == 1
    );
    assert(
        crisperwhisper::detail::timestamp_duplicate_prefix_words(
            repeated_seam,
            repeated_seam.size(),
            26.0,
            "Americans",
            25.90
        ) == 0
    );
    assert(crisperwhisper::detail::equivalent_word("we,", "WE"));
    return 0;
}
