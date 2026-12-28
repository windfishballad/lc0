// Reads the hash table of a Stockfish which searches the same positions, and
// gives it what this search finds. See duo_tables.h.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <vector>
#include <vector>

#include "chess/position.h"
#include "search/duo_tables.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace dag_classic {
class LowNode;
}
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

  // Whether the node has enough new visits to exchange news about it.
  bool WantsUpdate(double old_visits, double visits) const;

  struct Child {
    Move move;
    float visits;
    float policy;
  };
  // What to tell Stockfish about a position. Only collects, so that it is fast
  // enough for a place where the tree is locked. @q is for the side to move.
  // Sorts the children: by visits, then by policy.
  static Lc0Data MakeData(uint64_t key, float visits, float q,
                          std::span<Child> children);

  // About a node, collected while the tree was locked.
  struct News {
    dag_classic::LowNode* node;
    uint64_t key;
    Lc0Data data;
    // The present hint.
    uint16_t hint_move;
    uint8_t hint_depth;
    // Whether to look for a better one.
    bool wants_hint;
  };
  // A hint for a node: the move which Stockfish prefers.
  struct Hint {
    dag_classic::LowNode* node;
    uint64_t key;
    uint16_t move;
    uint8_t depth;
    // Whether the node has this move already, with another depth.
    bool same_move;
  };
  // Writes the news for Stockfish, and appends the hints which are new. It
  // takes some time: not to call while the tree is locked.
  void Exchange(std::span<const News> news, std::vector<Hint>* hints);
  // For positions which are new in the search. As many hints as keys, without
  // a move if there is none. Not to call while the tree is locked either.
  void AskAboutNew(std::span<const uint64_t> keys, std::vector<Hint>* hints);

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
    uint64_t probes = 0, hits = 0, with_move = 0, same_move = 0, depth = 0;
    void Add(const SfEntry& entry, bool same);
  };
  void AddCounts(const std::array<Counts, 4>& counts);

  std::string name_;
  std::string error_;
  SfTable stockfish_;
  Lc0Table own_;
  uint16_t generation_ = 0;
  float min_visits_ = 0;
  static constexpr int kMaxDepth = 64;
  // If its search was deep enough. With an upper bound all the moves were bad,
  // and this one is an old one.
  bool IsUsable(const SfEntry& entry) const {
    return gives_policy() && entry.move && entry.bound != kUpper &&
           entry.depth >= policy_depth_;
  }
  float policy_ = 0;
  int policy_depth_ = 0;
  // As many visits of lc0 find moves as good as a search of that depth.
  std::array<float, kMaxDepth + 1> worth_ = {};
  // New positions, then by visits: less than 100, less than 1000 and more.
  mutable std::mutex counts_mutex_;
  std::array<Counts, 4> counts_ = {};
};

}  // namespace duo
}  // namespace lczero
