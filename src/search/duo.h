// Reads the hash table of a Stockfish which searches the same positions, and
// gives it what this search finds. See duo_tables.h.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "chess/position.h"
#include "search/duo_tables.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace duo {

using namespace ::duo;

// The key of the position in the table of Stockfish. It is never 0, and the
// lowest bit tells whether Black is to move. @legal_moves are the ones of the
// position.
uint64_t PositionKey(const Position& position, const MoveList& legal_moves);

// The move as Stockfish encodes it. @move is from the point of view of the side
// to move.
uint16_t EncodeMove(Move move, bool black_to_move);

class Partner {
 public:
  static Partner& Get();
  static void PopulateOptions(OptionsParser* options);

  // Between searches. Creates the table if there is a new name.
  void StartSearch(const OptionsDict& options);
  void NewGame() { own_.Clear(); }

  // Whether there is a name.
  bool active() const { return own_.ok(); }

  // For a position which is new in the search. Returns the key.
  uint64_t NewPosition(const Position& position, const MoveList& legal_moves);

  // Whether the node has enough new visits for another entry.
  bool WantsUpdate(double old_visits, double visits) const;

  struct Child {
    Move move;
    float visits;
    float policy;
  };
  // Writes what lc0 knows for Stockfish. @q is for the side to move. Sorts the
  // children: by visits, then by policy.
  Lc0Data Publish(uint64_t key, float visits, float q,
                  std::span<Child> children);
  // @q is for the side to move. Sorts the children.
  // Returns the hint for the node.
  std::optional<SfEntry> Update(uint64_t key, float visits, float q,
                                std::span<Child> children);

  // The move which Stockfish prefers, if its search was deep enough. Nothing if
  // hints for the policy are off.
  std::optional<SfEntry> GetHint(uint64_t key) const;
  bool gives_policy() const { return policy_ > 0.0f && stockfish_.ok(); }
  // The part of the policy which goes to that move.
  float PolicyPart(int depth, float visits) const {
    const float worth = worth_[std::clamp(depth, 0, kMaxDepth)];
    return policy_ * worth / (worth + visits);
  }

  // About the search since the last start.
  std::string GetStats() const;

 private:
  struct Counts {
    std::atomic<uint64_t> probes, hits, with_move, same_move, depth;
  };

  std::string name_;
  std::string error_;
  SfTable stockfish_;
  Lc0Table own_;
  uint16_t generation_ = 0;
  float min_visits_ = 0;
  static constexpr int kMaxDepth = 64;
  std::optional<SfEntry> UsableHint(const SfEntry& entry) const;
  float policy_ = 0;
  int policy_depth_ = 0;
  // As many visits of lc0 find moves as good as a search of that depth.
  std::array<float, kMaxDepth + 1> worth_ = {};
  // New positions, then by visits: less than 100, less than 1000 and more.
  std::array<Counts, 4> counts_ = {};
};

}  // namespace duo
}  // namespace lczero
