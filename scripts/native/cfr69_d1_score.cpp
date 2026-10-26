#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace {
struct HistoryHand {
  std::uint64_t low;
  std::uint16_t high_hand;
  bool operator==(const HistoryHand& other) const {
    return low == other.low && high_hand == other.high_hand;
  }
};
struct HistoryHandHash {
  std::size_t operator()(const HistoryHand& key) const {
    std::uint64_t z = key.low ^ (std::uint64_t(key.high_hand) * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<std::size_t>(z ^ (z >> 31));
  }
};
}

// Preserve first-occurrence order, exactly like Python's insertion-ordered dict.
// This also preserves subsequent neural inference batch order and tie behavior.
extern "C" int cfr69_stable_groups(
    const std::uint8_t* packed, const std::int64_t* hands, int count,
    std::int32_t* first, std::int32_t* inverse) {
  std::unordered_map<HistoryHand, std::int32_t, HistoryHandHash> groups;
  groups.reserve(count < 16384 ? count : 16384);
  int unique = 0;
  for (int i = 0; i < count; ++i) {
    HistoryHand key;
    std::memcpy(&key.low, packed + i * 9, sizeof(key.low));
    key.high_hand = std::uint16_t(packed[i * 9 + 8]) |
                    (std::uint16_t(hands[i]) << 8);
    auto result = groups.emplace(key, unique);
    if (result.second) first[unique++] = i;
    inverse[i] = result.first->second;
  }
  return unique;
}

// Candidate rows are existing contiguous [opponent_hand, action] float32
// probability arrays.  The pointer table avoids stacking and copying them.
extern "C" void cfr69_d1_scores(
    const std::uint64_t* candidate_ptrs,
    const std::int32_t* claims,
    int candidate_count,
    const std::int32_t* hands,
    int hand_count,
    const double* reach,
    const double* blockers,
    const std::uint8_t* truth,
    int last_claim,
    int hand_total,
    int claim_total,
    double* scores) {
  const int action_stride = claim_total + 1;
  for (int i = 0; i < hand_count; ++i) {
    const int h = hands[i];
    const double* blockers_h = blockers + h * hand_total;
    const std::uint8_t* truth_h = truth + h * hand_total * claim_total;
    double call = 0.0;
    for (int n = 0; n < hand_total; ++n) {
      call += blockers_h[n] * reach[n] *
              (1.0 - truth_h[n * claim_total + last_claim]);
    }
    scores[i * (candidate_count + 1)] = call;
    for (int j = 0; j < candidate_count; ++j) {
      const int claim = claims[j];
      const auto* probabilities = reinterpret_cast<const float*>(
          static_cast<std::uintptr_t>(candidate_ptrs[j]));
      double call_value = 0.0;
      double leaf_value = 0.0;
      for (int n = 0; n < hand_total; ++n) {
        const double mass = blockers_h[n] * reach[n];
        if (mass == 0.0) continue;
        const std::uint8_t* true_n = truth_h + n * claim_total;
        const float* prob_n = probabilities + n * action_stride;
        call_value += mass * prob_n[0] * true_n[claim];
        double false_raise_probability = 0.0;
        for (int next = claim + 1; next < claim_total; ++next) {
          false_raise_probability +=
              static_cast<double>(prob_n[next + 1]) * (1.0 - true_n[next]);
        }
        leaf_value += mass * false_raise_probability;
      }
      scores[i * (candidate_count + 1) + j + 1] =
          call_value + leaf_value;
    }
  }
}
