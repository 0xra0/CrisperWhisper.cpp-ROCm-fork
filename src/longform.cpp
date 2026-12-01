#include "longform.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <utility>

namespace crisperwhisper::detail {
namespace {

std::string lowercase(const std::string & value) {
    std::string result = value;
    std::transform(
        result.begin(), result.end(), result.begin(),
        [](const unsigned char character) {
            return static_cast<char>(std::tolower(character));
        }
    );
    return result;
}

template <typename Item, typename WordOf>
StitchResult stitch_impl(
    std::vector<Item> & accumulated,
    const std::vector<Item> & next,
    const double overlap_seconds,
    WordOf word_of
) {
    const std::size_t estimated_overlap_words = std::max<std::size_t>(
        static_cast<std::size_t>(std::max(0.0, overlap_seconds) * 4.0),
        10
    );
    const std::size_t suffix_start =
        accumulated.size() > estimated_overlap_words
            ? accumulated.size() - estimated_overlap_words
            : 0;
    const std::size_t prefix_size =
        std::min(next.size(), estimated_overlap_words);

    std::vector<std::string> suffix;
    suffix.reserve(accumulated.size() - suffix_start);
    for (std::size_t i = suffix_start; i < accumulated.size(); ++i) {
        suffix.push_back(word_of(accumulated[i]));
    }
    std::vector<std::string> prefix;
    prefix.reserve(prefix_size);
    for (std::size_t i = 0; i < prefix_size; ++i) {
        prefix.push_back(word_of(next[i]));
    }

    const LcsMatch match = longest_common_contiguous_words(suffix, prefix);
    if (match.length == 0) {
        accumulated.insert(accumulated.end(), next.begin(), next.end());
        return {};
    }

    const std::size_t cut =
        suffix_start + match.start_left + match.length;
    accumulated.resize(cut);
    accumulated.insert(
        accumulated.end(),
        next.begin() + static_cast<std::ptrdiff_t>(
            match.start_right + match.length
        ),
        next.end()
    );

    std::ostringstream words;
    for (std::size_t i = 0; i < match.length; ++i) {
        if (i != 0) {
            words << ' ';
        }
        words << prefix[match.start_right + i];
    }
    return {match.length, words.str()};
}

} // namespace

LcsMatch longest_common_contiguous_words(
    const std::vector<std::string> & left,
    const std::vector<std::string> & right
) {
    if (left.empty() || right.empty()) {
        return {};
    }

    LcsMatch best;
    std::vector<std::size_t> previous(right.size() + 1, 0);
    for (std::size_t i = 1; i <= left.size(); ++i) {
        std::vector<std::size_t> current(right.size() + 1, 0);
        for (std::size_t j = 1; j <= right.size(); ++j) {
            if (lowercase(left[i - 1]) == lowercase(right[j - 1])) {
                current[j] = previous[j - 1] + 1;
                if (current[j] > best.length) {
                    best.length = current[j];
                    best.start_left = i - best.length;
                    best.start_right = j - best.length;
                }
            }
        }
        previous.swap(current);
    }
    return best;
}

StitchResult stitch_words(
    std::vector<std::string> & accumulated,
    const std::vector<std::string> & next,
    const double overlap_seconds
) {
    return stitch_impl(
        accumulated, next, overlap_seconds,
        [](const std::string & word) { return word; }
    );
}

StitchResult stitch_aligned_words(
    std::vector<AlignedWord> & accumulated,
    const std::vector<AlignedWord> & next,
    const double overlap_seconds
) {
    // Word-aligned long-form chunks carry absolute timestamps by the time
    // this function is called.  A text-only LCS is unsafe here: a common
    // phrase (for example "on", "the", "we are") can occur twice inside
    // the overlap search window and make the stitcher cut at the wrong
    // occurrence, dropping valid speech.  Require lexical *and temporal*
    // agreement for an aligned-word seam match.
    if (accumulated.empty()) {
        accumulated = next;
        return {};
    }
    if (next.empty()) {
        return {};
    }

    const std::size_t estimated_overlap_words = std::max<std::size_t>(
        static_cast<std::size_t>(std::max(0.0, overlap_seconds) * 4.0),
        10
    );
    const std::size_t suffix_start =
        accumulated.size() > estimated_overlap_words
            ? accumulated.size() - estimated_overlap_words
            : 0;
    const std::size_t prefix_size =
        std::min(next.size(), estimated_overlap_words);

    // Supervised alignment is normally accurate to much less than this.
    // 0.75 s leaves room for difficult/noisy speech while still preventing
    // a repeated phrase many seconds away from becoming the stitch seam.
    constexpr double kTimeToleranceSeconds = 0.75;

    const auto midpoint = [](const AlignedWord & word)
        -> std::optional<double> {
        if (!word.start_seconds.has_value() ||
            !word.end_seconds.has_value()) {
            return std::nullopt;
        }
        return (*word.start_seconds + *word.end_seconds) * 0.5;
    };

    LcsMatch best;
    std::vector<std::size_t> previous(prefix_size + 1, 0);
    for (std::size_t i = 1;
         i <= accumulated.size() - suffix_start;
         ++i) {
        std::vector<std::size_t> current(prefix_size + 1, 0);
        const auto & left = accumulated[suffix_start + i - 1];
        const auto left_mid = midpoint(left);
        for (std::size_t j = 1; j <= prefix_size; ++j) {
            const auto & right = next[j - 1];
            const auto right_mid = midpoint(right);
            const bool text_matches =
                lowercase(left.word) == lowercase(right.word);
            const bool time_matches =
                left_mid.has_value() && right_mid.has_value() &&
                std::abs(*left_mid - *right_mid) <=
                    kTimeToleranceSeconds;
            if (text_matches && time_matches) {
                current[j] = previous[j - 1] + 1;
                if (current[j] > best.length) {
                    best.length = current[j];
                    best.start_left = i - best.length;
                    best.start_right = j - best.length;
                }
            }
        }
        previous.swap(current);
    }

    if (best.length == 0) {
        // No trustworthy temporal seam was found.  Preserving both chunks is
        // safer than deleting speech based on a coincidental text match.
        accumulated.insert(accumulated.end(), next.begin(), next.end());
        std::stable_sort(
            accumulated.begin(), accumulated.end(),
            [](const AlignedWord & a, const AlignedWord & b) {
                if (!a.start_seconds.has_value()) return false;
                if (!b.start_seconds.has_value()) return true;
                return *a.start_seconds < *b.start_seconds;
            }
        );
        return {};
    }

    const std::size_t cut =
        suffix_start + best.start_left + best.length;
    accumulated.resize(cut);
    accumulated.insert(
        accumulated.end(),
        next.begin() + static_cast<std::ptrdiff_t>(
            best.start_right + best.length
        ),
        next.end()
    );

    std::ostringstream words;
    for (std::size_t i = 0; i < best.length; ++i) {
        if (i != 0) words << ' ';
        words << next[best.start_right + i].word;
    }
    return {best.length, words.str()};
}

std::vector<TokenProvenance> merge_token_sequences(
    const std::vector<std::vector<int>> & sequences
) {
    if (sequences.empty()) {
        return {};
    }

    std::vector<TokenProvenance> merged;
    merged.reserve(sequences.front().size());
    for (std::size_t i = 0; i < sequences.front().size(); ++i) {
        merged.push_back({sequences.front()[i], 0, i});
    }

    for (std::size_t chunk = 1; chunk < sequences.size(); ++chunk) {
        std::vector<TokenProvenance> next;
        next.reserve(sequences[chunk].size());
        for (std::size_t i = 0; i < sequences[chunk].size(); ++i) {
            next.push_back({sequences[chunk][i], chunk, i});
        }

        std::size_t best_index = 0;
        double best_score = 0.0;
        for (std::size_t length = 1; length <= next.size(); ++length) {
            const std::size_t compared = std::min(length, merged.size());
            const std::size_t merged_start = merged.size() - compared;
            std::size_t matches = 0;
            for (std::size_t i = 0; i < compared; ++i) {
                if (merged[merged_start + i].token == next[i].token) {
                    ++matches;
                }
            }
            const double score =
                static_cast<double>(matches) /
                    static_cast<double>(length) +
                static_cast<double>(length) / 10'000.0;
            if (matches > 1 && score > best_score) {
                best_index = length;
                best_score = score;
            }
        }
        merged.insert(
            merged.end(),
            next.begin() + static_cast<std::ptrdiff_t>(best_index),
            next.end()
        );
    }
    return merged;
}

} // namespace crisperwhisper::detail
