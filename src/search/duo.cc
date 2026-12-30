#include "search/duo.h"

#include <algorithm>
#include <bit>
#include <cmath>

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

const OptionId kValueId{
    "duo-value", "DuoValue",
    "Weight of the values of Stockfish when moves are chosen. At 1, a search of "
    "depth 16 counts as 1000 visits, twice as many for each two plies more. "
    "Only choices use them, the averages stay the ones of lc0. 0 doesn't use "
    "them."};
const OptionId kValueDepthId{
    "duo-value-depth", "DuoValueDepth",
    "Depth from which the values of Stockfish are used."};
const OptionId kValueScaleId{
    "duo-value-scale", "DuoValueScale",
    "Factor for the values of Stockfish, which makes them comparable to the "
    "ones of the net."};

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

int CountMaterial(const ChessBoard& board) {
  return board.pawns().count() +
         3 * (board.knights().count() + board.bishops().count()) +
         5 * board.rooks().count() + 9 * board.queens().count();
}

float ValueToQ(float value, int material) {
  // From win_rate_params() of Stockfish.
  const float m = std::clamp(material, 17, 78) / 58.0f;
  const float a =
      ((-142.72052667f * m + 372.35176398f) * m - 340.71073572f) * m +
      415.23490212f;
  const float b =
      ((5.93832785f * m + 15.61267078f) * m - 30.57816876f) * m + 69.63866711f;
  return 1.0f / (1.0f + std::exp((a - value) / b)) -
         1.0f / (1.0f + std::exp((a + value) / b));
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
  options->Add<FloatOption>(kValueId, 0.0f, 100.0f) = 0.0f;
  options->Add<IntOption>(kValueDepthId, 1, 100) = 16;
  options->Add<FloatOption>(kValueScaleId, 0.01f, 100.0f) = 1.0f;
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
  value_ = options.Get<float>(kValueId);
  value_depth_ = options.Get<int>(kValueDepthId);
  value_scale_ = options.Get<float>(kValueScaleId);
  // Judged by a deep search, the moves of depth 16 are as good as the ones of
  // BT6 after 1000 visits. Doubles every two plies.
  for (int d = 0; d <= kMaxDepth; ++d) {
    worth_[d] = 1000.0f * std::exp2((d - 16) / 2.0f);
  }
  ++generation_;
  error_.clear();
  stockfish_.Open(name, &error_);
  for (auto& c : counts_) {
    c.probes = c.hits = c.with_move = c.same_move = c.depth = c.values = 0;
    c.own2 = c.other2 = c.both = 0.0;
  }
}

uint64_t Partner::NewPosition(const Position& position,
                              const MoveList& legal_moves) {
  const uint64_t key = PositionKey(position, legal_moves);
  auto& c = counts_[0];
  c.probes.fetch_add(1, std::memory_order_relaxed);
  if (SfEntry entry; stockfish_.Probe(key, &entry)) {
    c.hits.fetch_add(1, std::memory_order_relaxed);
    c.depth.fetch_add(std::max(0, entry.depth), std::memory_order_relaxed);
    if (entry.move) {
      c.with_move.fetch_add(1, std::memory_order_relaxed);
      // Counts the legal ones here: all of them should be.
      for (const Move move : legal_moves) {
        if (EncodeMove(move, key & 1) != entry.move) continue;
        c.same_move.fetch_add(1, std::memory_order_relaxed);
        break;
      }
    }
  }
  return key;
}

bool Partner::WantsUpdate(double old_visits, double visits) const {
  if (visits < min_visits_) return false;
  // Four times for each doubling.
  auto step = [](double x) {
    return std::bit_cast<uint32_t>(static_cast<float>(x)) >> 21;
  };
  return old_visits < min_visits_ || step(old_visits) != step(visits);
}

std::optional<SfEntry> Partner::GetHint(uint64_t key) const {
  SfEntry entry;
  if (!(gives_policy() || gives_value()) || !stockfish_.Probe(key, &entry)) {
    return {};
  }
  return entry;
}

void Partner::CompareValues(float visits, float q, float stockfish_q) {
  auto& c = counts_[visits < 100 ? 1 : visits < 1000 ? 2 : 3];
  c.values.fetch_add(1, std::memory_order_relaxed);
  c.own2.fetch_add(q * q, std::memory_order_relaxed);
  c.other2.fetch_add(stockfish_q * stockfish_q, std::memory_order_relaxed);
  c.both.fetch_add(q * stockfish_q, std::memory_order_relaxed);
}

Lc0Data Partner::Publish(uint64_t key, float visits, float q,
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
  own_.Write(key, data, generation_);
  return data;
}

std::optional<SfEntry> Partner::Update(uint64_t key, float visits, float q,
                                       std::span<Child> children) {
  const Lc0Data data = Publish(key, visits, q, children);

  auto& c = counts_[visits < 100 ? 1 : visits < 1000 ? 2 : 3];
  c.probes.fetch_add(1, std::memory_order_relaxed);
  if (SfEntry entry; stockfish_.Probe(key, &entry)) {
    c.hits.fetch_add(1, std::memory_order_relaxed);
    c.depth.fetch_add(std::max(0, entry.depth), std::memory_order_relaxed);
    if (entry.move) {
      c.with_move.fetch_add(1, std::memory_order_relaxed);
      c.same_move.fetch_add(entry.move == data.moves[0],
                            std::memory_order_relaxed);
    }
    if (gives_policy() || gives_value()) return entry;
  }
  return {};
}

std::string Partner::GetStats() const {
  std::string result = "duo lc0";
  if (!error_.empty()) result += " (" + error_ + ")";
  constexpr const char* kNames[] = {"new", "n<100", "n<1000", "n1000+"};
  for (int i = 0; i < 4; ++i) {
    const auto& c = counts_[i];
    const uint64_t hits = c.hits;
    result += std::string(" | ") + kNames[i] + " probes " +
              std::to_string(c.probes) + " hits " + std::to_string(hits) +
              " depth " + std::to_string(hits ? c.depth / hits : 0) +
              " moves " + std::to_string(c.with_move) +
              (i ? " same " : " legal ") + std::to_string(c.same_move);
    // The typical sizes of the values, and how well they agree.
    if (const uint64_t n = c.values) {
      const double own = std::sqrt(c.own2 / n), other = std::sqrt(c.other2 / n);
      result += " values " + std::to_string(n) + " size " +
                std::to_string(own) + " sf " + std::to_string(other) +
                " correlation " +
                std::to_string(c.both / n / std::max(1e-9, own * other));
    }
  }
  return result;
}

}  // namespace duo
}  // namespace lczero
