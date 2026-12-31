#include "search/duo.h"

#include <algorithm>
#include <bit>
#include <cmath>

#include "rmob/rmob.h"
#include "utils/bititer.h"
#include "utils/exception.h"

namespace lczero {
namespace duo {
namespace {

const OptionId kNameId{
    "duo-name", "DuoName",
    "Name shared with a Stockfish which searches the same positions, so that "
    "both can read what the other finds."};
const OptionId kHashId{"duo-hash", "DuoHash",
                       "Size in MB of the table which Stockfish can read."};
const OptionId kMinVisitsId{
    "duo-min-visits", "DuoMinVisits",
    "Visits which a position needs to be in the table for Stockfish."};

const OptionId kPolicyId{
    "duo-policy", "DuoPolicy",
    "Part of the policy which goes to the move of Stockfish in a position with "
    "few visits. 0 doesn't use its moves."};
const OptionId kPolicyDepthId{
    "duo-policy-depth", "DuoPolicyDepth",
    "Depth from which the moves of Stockfish are used."};
const OptionId kPolicyVisitsId{
    "duo-policy-visits", "DuoPolicyVisits",
    "Visits of a position at which the move of Stockfish has lost half of its "
    "part of the policy, if it was found by a search of depth 16."};
const OptionId kPolicySlopeId{
    "duo-policy-slope", "DuoPolicySlope",
    "How many times these visits double for each ply more."};

const Zobrist& GetZobrist() {
  static const Zobrist zobrist;
  return zobrist;
}

}  // namespace

uint64_t PositionKey(const Position& position, const MoveList& legal_moves) {
  const Zobrist& z = GetZobrist();
  const ChessBoard& board = position.GetBoard();
  const bool black = position.IsBlackToMove();
  uint64_t key = black;
  auto add = [&](BitBoard squares, int type) {
    for (const Square square : squares) {
      const int color = board.ours().get(square) != black ? 0 : 8;
      key ^= z.psq[color + type][square.as_idx() ^ (black ? 56 : 0)];
    }
  };
  add(board.pawns(), 1);
  add(board.knights(), 2);
  add(board.bishops(), 3);
  add(board.rooks(), 4);
  add(board.queens(), 5);
  add(board.kings(), 6);

  const int castlings = board.castlings().as_int();
  key ^= z.castling[black ? (castlings >> 2) | ((castlings & 3) << 2)
                          : castlings];
  // Only if the capture is legal.
  for (const Move move : legal_moves) {
    if (move.is_en_passant()) {
      key ^= z.en_passant[move.to().file().idx];
      break;
    }
  }
  // With reset mobility the value also depends on the accrual and on the komi
  // (0 without one, it still separates these positions from normal chess),
  // as in Position::adjust_key50 of Stockfish. The numbers are even, so that the
  // lowest bit stays the side to move.
  if (rmob::IsActive()) {
    if (const int accrual = position.GetAccrual()) {
      key ^= Zobrist::MakeKey(1000 + accrual);
    }
    key ^= Zobrist::MakeKey(2000 + rmob::Komi());
    if (!rmob::HasRule50(position)) return key;
  }
  return Zobrist::WithRule50(key, position.GetRule50Ply());
}

uint16_t EncodeMove(Move move, bool black_to_move) {
  if (black_to_move) move.Flip();
  uint16_t result = (move.from().as_idx() << 6) | move.to().as_idx();
  if (move.is_promotion()) {
    // Knight, queen, rook, bishop here. Knight, bishop, rook, queen there.
    constexpr int kPieces[] = {0, 3, 2, 1};
    result |= (1 << 14) | (kPieces[move.promotion().idx] << 12);
  } else if (move.is_en_passant()) {
    result |= 2 << 14;
  } else if (move.is_castling()) {
    result |= 3 << 14;
  }
  return result;
}

Partner& Partner::Get() {
  static Partner partner;
  return partner;
}

void Partner::PopulateOptions(OptionsParser* options) {
  options->Add<StringOption>(kNameId) = "";
  options->Add<IntOption>(kHashId, 1, 65536) = 64;
  options->Add<FloatOption>(kMinVisitsId, 1.0f, 1e9f) = 1.0f;
  options->Add<FloatOption>(kPolicyId, 0.0f, 1.0f) = 0.0f;
  options->Add<IntOption>(kPolicyDepthId, 1, 100) = 16;
  options->Add<FloatOption>(kPolicyVisitsId, 1.0f, 1e9f) = 1000.0f;
  options->Add<FloatOption>(kPolicySlopeId, 0.0f, 3.0f) = 0.5f;
}

void Partner::StartSearch(const OptionsDict& options) {
  const std::string name = options.Get<std::string>(kNameId);
  if (name != name_) {
    own_.Close();
    name_ = name;
    if (!name.empty() && !own_.Create(name, options.Get<int>(kHashId))) {
      name_.clear();
      throw Exception("Can't create the table for Stockfish.");
    }
  }
  if (!active()) return;
  min_visits_ = options.Get<float>(kMinVisitsId);
  policy_ = options.Get<float>(kPolicyId);
  policy_depth_ = options.Get<int>(kPolicyDepthId);
  // The defaults: judged by a deep search, the moves of depth 16 are as good as
  // the ones of BT6 after 1000 visits. Doubles every two plies.
  const float policy_visits = options.Get<float>(kPolicyVisitsId);
  const float policy_slope = options.Get<float>(kPolicySlopeId);
  for (int d = 0; d <= kMaxDepth; ++d) {
    worth_[d] = policy_visits * std::exp2((d - 16) * policy_slope);
  }
  ++generation_;
  own_.NewSearch();
  error_.clear();
  stockfish_.Open(name, &error_);
  counts_ = {};
}

bool Partner::WantsUpdate(double old_visits, double visits) const {
  if (visits < min_visits_) return false;
  // Once for each doubling.
  auto step = [](double x) {
    return std::bit_cast<uint32_t>(static_cast<float>(x)) >> 23;
  };
  return old_visits < min_visits_ || step(old_visits) != step(visits);
}

Lc0Data Partner::MakeData(uint64_t key, float visits, float q,
                          std::span<Child> children) {
  Lc0Data data;
  data.visits = visits;
  data.q = std::clamp(q, -1.0f, 1.0f);
  float total = 0.0f;
  for (const Child& child : children) total += child.visits;
  const size_t count = std::min<size_t>(kMoves, children.size());
  std::partial_sort(
      children.begin(), children.begin() + count, children.end(),
      [](const Child& a, const Child& b) {
        return a.visits != b.visits ? a.visits > b.visits
                                    : a.policy > b.policy;
      });
  for (size_t i = 0; i < count; ++i) {
    data.moves[i] = EncodeMove(children[i].move, key & 1);
    if (total > 0.0f) {
      data.shares[i] =
          std::clamp(children[i].visits / total, 0.0f, 1.0f) * 65535;
    }
  }
  return data;
}

void Partner::Exchange(std::span<const News> news, std::vector<Hint>* hints) {
  constexpr size_t kAhead = 8;
  for (size_t i = 0; i < news.size(); ++i) {
    if (i + kAhead < news.size()) own_.Prefetch(news[i + kAhead].key);
    own_.Write(news[i].key, news[i].data, generation_);
  }

  std::vector<const News*> asked;
  std::vector<uint64_t> keys;
  asked.reserve(news.size());
  keys.reserve(news.size());
  for (const News& n : news) {
    if (!n.wants_hint) continue;
    asked.push_back(&n);
    keys.push_back(n.key);
  }
  std::vector<SfEntry> entries(keys.size());
  stockfish_.ProbeMany(keys.data(), entries.data(), keys.size());
  std::array<Counts, 4> counts;
  for (size_t i = 0; i < asked.size(); ++i) {
    const News& n = *asked[i];
    const SfEntry& entry = entries[i];
    const float visits = n.data.visits;
    counts[visits < 100 ? 1 : visits < 1000 ? 2 : 3].Add(
        entry, entry.move == n.data.moves[0]);
    if (!IsUsable(entry)) continue;
    const auto depth = static_cast<uint8_t>(std::clamp(entry.depth, 0, 255));
    const bool same = entry.move == n.hint_move;
    if (same && depth == n.hint_depth) continue;
    hints->push_back({n.node, n.key, entry.move, depth, same});
  }
  AddCounts(counts);
}

void Partner::AskAboutNew(std::span<const uint64_t> keys,
                          std::vector<Hint>* hints) {
  std::vector<SfEntry> entries(keys.size());
  stockfish_.ProbeMany(keys.data(), entries.data(), keys.size());
  std::array<Counts, 4> counts;
  hints->clear();
  hints->reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    const SfEntry& entry = entries[i];
    counts[0].Add(entry, false);
    const bool usable = IsUsable(entry);
    hints->push_back(
        {nullptr, keys[i], usable ? entry.move : uint16_t{0},
         static_cast<uint8_t>(std::clamp(entry.depth, 0, 255)), false});
  }
  AddCounts(counts);
}

void Partner::Counts::Add(const SfEntry& entry, bool same) {
  ++probes;
  if (entry.bound == kNoBound && !entry.move) return;
  ++hits;
  depth += std::max(0, entry.depth);
  if (!entry.move) return;
  ++with_move;
  same_move += same;
}

void Partner::AddCounts(const std::array<Counts, 4>& counts) {
  std::lock_guard lock(counts_mutex_);
  for (size_t i = 0; i < counts.size(); ++i) {
    counts_[i].probes += counts[i].probes;
    counts_[i].hits += counts[i].hits;
    counts_[i].with_move += counts[i].with_move;
    counts_[i].same_move += counts[i].same_move;
    counts_[i].depth += counts[i].depth;
  }
}

std::string Partner::GetStats() const {
  std::lock_guard lock(counts_mutex_);
  std::string result = "duo lc0";
  if (!error_.empty()) result += " (" + error_ + ")";
  constexpr const char* kNames[] = {"new", "n<100", "n<1000", "n1000+"};
  for (int i = 0; i < 4; ++i) {
    const auto& c = counts_[i];
    const uint64_t hits = c.hits;
    result += std::string(" | ") + kNames[i] + " probes " +
              std::to_string(c.probes) + " hits " + std::to_string(hits) +
              " depth " + std::to_string(hits ? c.depth / hits : 0) +
              " moves " + std::to_string(c.with_move);
    if (i) result += " same " + std::to_string(c.same_move);
  }
  return result;
}

}  // namespace duo
}  // namespace lczero
