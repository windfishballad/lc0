/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#include "rmob/rmob.h"

#include <cmath>
#include <cstdlib>

#include "rmob/rmobprobe.h"
#include "syzygy/syzygy.h"

namespace lczero::rmob {
namespace {

// With this komi, or its opposite, only a mate is good enough: draws are all
// lost for the side which gives the komi.
constexpr int kKomiMateOnly = 1;

int max_cardinality = 0;
std::atomic<bool> active_in_use{false};
std::atomic<int> cardinality{0};
std::atomic<int> komi_in_use{0};

int CountPieces(const Position& pos) {
  return (pos.GetBoard().ours() | pos.GetBoard().theirs()).count();
}

RmobPosition ToRmob(const Position& pos) {
  // The board is mirrored for black.
  const ChessBoard& board = pos.GetBoard();
  const bool black = pos.IsBlackToMove();
  auto convert = [black](BitBoard b) {
    if (black) b.Mirror();
    return b.as_int();
  };
  RmobPosition result;
  result.white = convert(black ? board.theirs() : board.ours());
  result.black = convert(black ? board.ours() : board.theirs());
  result.kings = convert(board.kings());
  result.queens = convert(board.queens());
  result.rooks = convert(board.rooks());
  result.bishops = convert(board.bishops());
  result.knights = convert(board.knights());
  result.pawns = convert(board.pawns());
  result.black_to_play = black;
  result.ep_square = 0;
  // Only their pawn can have just moved: it is marked on rank 8.
  for (const Square square : board.en_passant()) {
    if (square.rank() != kRank8) continue;
    result.ep_square = Square(square.file(), black ? kRank3 : kRank6).as_idx();
  }
  result.castling = !board.castlings().no_legal_castle();
  return result;
}

// Result for the side to move of a reset mobility score with the komi: 1 for a
// win, 0 for a draw, -1 for a loss.
int KomiResult(int score, bool black_to_move) {
  // The side which gives the komi has to secure better.
  const int komi = std::abs(Komi());
  const bool gives = black_to_move == (Komi() < 0);
  const int secured = gives ? score : -score;
  // In quarters of G. If this side has not secured anything, it loses.
  const int g = secured > 0 ? 2 * (kScoreMate - secured) : komi + 1;
  const int result = (g < komi) - (g > komi);
  return gives ? result : -result;
}

// Whether the side to move gives a komi for which only a mate is enough, or
// receives one.
bool GivesMateOnly(const Position& pos) {
  return Komi() == (pos.IsBlackToMove() ? -kKomiMateOnly : kKomiMateOnly);
}
bool ReceivesMateOnly(const Position& pos) {
  return Komi() == (pos.IsBlackToMove() ? kKomiMateOnly : -kKomiMateOnly);
}

int AddOwnMobility(const Position& pos, int accrual) {
  bool in_check;
  const int count =
      pos.GetBoard().CountLegalMoves(kMaxTrackedMobility + 1, &in_check);
  if (count == 0 || count > kMaxTrackedMobility) return accrual;
  return AddMobility(accrual, count, in_check);
}

constexpr Outcome kWin{GameResult::WHITE_WON, 1.0f};
constexpr Outcome kLoss{GameResult::BLACK_WON, -1.0f};

}  // namespace

int LoadTablebases(const std::string& paths) {
  rmob_free();
  max_cardinality = paths.empty() ? 0 : rmob_init(paths.c_str());
  return max_cardinality;
}

bool Configure(bool active, int probe_limit, int komi) {
  const int new_cardinality =
      active ? std::min(probe_limit, max_cardinality) : 0;
  if (!active) komi = 0;
  const bool changed = active != active_in_use ||
                       new_cardinality != cardinality || komi != komi_in_use;
  active_in_use = active;
  cardinality = new_cardinality;
  komi_in_use = komi;
  // With a komi, only the accruals which don't lose for the side which gives it
  // matter: none if the komi is less than G1.
  g_tracked_mobility = !active     ? 0
                       : komi == 0 ? kDefaultTrackedMobility
                                   : std::abs(komi) / 4;
  return changed;
}

bool IsActive() { return active_in_use.load(std::memory_order_relaxed); }

int Cardinality() { return cardinality.load(std::memory_order_relaxed); }

int Komi() { return komi_in_use.load(std::memory_order_relaxed); }

int KomiToMove(const Position& pos) {
  return pos.IsBlackToMove() ? -Komi() : Komi();
}

bool ParseKomi(std::string_view text, int* komi) {
  const bool negative = !text.empty() && text[0] == '-';
  std::string number(text.substr(negative));
  if (!number.empty() && (number[0] == 'G' || number[0] == 'g')) {
    number.erase(0, 1);
  }
  if (number.empty() ||
      number.find_first_not_of("0123456789.") != std::string::npos) {
    return false;
  }
  char* end;
  const double g = std::strtod(number.c_str(), &end);
  if (*end || g >= 64 || 4 * g != std::floor(4 * g)) return false;
  *komi = static_cast<int>(negative ? -4 * g : 4 * g);
  return true;
}

bool HasRule50(const Position& pos) {
  const int limit = Cardinality();
  return limit == 0 || CountPieces(pos) > limit;
}

Outcome ScoreOutcome(int score, bool black_to_move) {
  if (std::abs(score) == kScoreMate) return score > 0 ? kWin : kLoss;
  if (Komi() != 0) {
    const int result = KomiResult(score, black_to_move);
    return result > 0 ? kWin : result < 0 ? kLoss : Outcome{};
  }
  if (score == 0) return {};
  const float wl = std::ldexp(1.0f, std::abs(score) - kScoreMate);
  return {GameResult::DRAW, score > 0 ? wl : -wl};
}

Outcome StalematedOutcome(const Position& pos) {
  if (!IsActive()) return {};
  return ScoreOutcome(-kScoreStalemate, pos.IsBlackToMove());
}

Outcome AccrualOutcome(const Position& pos) {
  if (!IsActive()) return {};
  return ScoreOutcome(pos.GetAccrual(), pos.IsBlackToMove());
}

float MaxDrawWL() { return IsActive() && Komi() == 0 ? 0.5f : 0.0f; }

TablebaseInfo ProbeTablebases(const Position& pos, SyzygyTablebase* syzygy) {
  using Kind = TablebaseInfo::Kind;
  const int pieces = CountPieces(pos);
  const int rmob_limit = Cardinality();
  const int syzygy_limit = syzygy ? syzygy->max_cardinality() : 0;
  const bool after_reset = pos.GetRule50Ply() == 0;
  if (pieces > std::max(rmob_limit, syzygy_limit) ||
      !pos.GetBoard().castlings().no_legal_castle()) {
    return {};
  }

  if (pieces <= rmob_limit && after_reset) {
    const RmobPosition position = ToRmob(pos);
    int score;
    if (rmob_probe(&position, &score)) {
      return {.kind = Kind::kTerminal,
              .is_rmob = true,
              .outcome = ScoreOutcome(score, pos.IsBlackToMove())};
    }
  }

  // The normal rules only need the positions after a reset. With reset mobility
  // the other ones are useful too: whatever the 50-move counter is, a drawn
  // position can't be worth more than a stalemate.
  if (pieces > syzygy_limit || (!after_reset && !IsActive())) return {};
  ProbeState state;
  WDLScore wdl = syzygy->probe_wdl(pos, &state);
  // Only fail state means the WDL is wrong, probe_wdl may produce correct
  // result with a state other than OK.
  if (state == FAIL) return {};
  if (!HasRule50(pos)) {
    if (wdl == WDL_CURSED_WIN) wdl = WDL_WIN;
    if (wdl == WDL_BLESSED_LOSS) wdl = WDL_LOSS;
  }

  auto terminal = [](Outcome outcome) {
    return TablebaseInfo{.kind = Kind::kTerminal, .outcome = outcome};
  };
  // Wins and losses are only sure, and only make progress, after a reset.
  if (after_reset && wdl == WDL_WIN) return terminal(kWin);
  if (after_reset && wdl == WDL_LOSS) return terminal(kLoss);
  // Cursed wins and blessed losses count as draws.
  if (!IsActive()) return terminal({});

  if (Komi() != 0) {
    // If only a mate is good enough, a side which gives the komi and can't win
    // has lost. Otherwise nothing is known about draws.
    if (GivesMateOnly(pos) && wdl <= WDL_DRAW) return terminal(kLoss);
    if (ReceivesMateOnly(pos) && wdl >= WDL_DRAW) return terminal(kWin);
    return {};
  }

  // A win which is prevented by the 50-move rule may still be one, as this rule
  // stops at the cardinality of the reset mobility tablebases. So only the
  // other side is limited to a stalemate.
  return {.kind = Kind::kRange,
          .lower = wdl >= WDL_DRAW ? GameResult::DRAW : GameResult::BLACK_WON,
          .upper = wdl <= WDL_DRAW ? GameResult::DRAW : GameResult::WHITE_WON};
}

int ProbeDistance(const Position& pos) {
  const RmobPosition position = ToRmob(pos);
  int score;
  int distance;
  if (!rmob_probe_dto(&position, &score, &distance)) return -1;
  // It is in moves of the side which benefits from the outcome.
  return std::max(2 * distance - (score > 0), 0);
}

bool SyzygyRootMoves(const PositionHistory& history, SyzygyTablebase* syzygy,
                     bool fast_play, MoveList* moves, bool* decided) {
  const Position& pos = history.Last();
  *decided = false;
  if (!syzygy || !pos.GetBoard().castlings().no_legal_castle() ||
      CountPieces(pos) > syzygy->max_cardinality()) {
    return false;
  }

  std::vector<int> ranks;
  const bool has_dtz =
      syzygy->root_probe(pos,
                         fast_play || history.DidRepeatSinceLastZeroingMove(),
                         false, moves, &ranks);
  if (!has_dtz && !syzygy->root_probe_wdl(pos, moves, &ranks)) return false;

  // Certain wins and losses, see root_probe(). Without a 50-move rule there are
  // no cursed wins nor blessed losses.
  const int decisive_rank = HasRule50(pos) ? 900 : 1;
  const int best_rank = *std::max_element(ranks.begin(), ranks.end());
  if (std::abs(best_rank) >= decisive_rank) {
    *decided = has_dtz;
    return true;
  }

  // Ranks the draws again, they are all equal unless only a mate is enough.
  auto rank_draw = [&](int rank) {
    if (rank <= -decisive_rank) return -2;
    if (GivesMateOnly(pos)) return rank <= 0 ? -1 : 0;
    if (ReceivesMateOnly(pos)) return rank >= 0 ? 1 : 0;
    return 0;
  };
  for (int& rank : ranks) rank = rank_draw(rank);
  const int best_draw = *std::max_element(ranks.begin(), ranks.end());
  const MoveList legal_moves = pos.GetBoard().GenerateLegalMoves();
  moves->clear();
  for (size_t i = 0; i < legal_moves.size(); ++i) {
    if (ranks[i] == best_draw) moves->push_back(legal_moves[i]);
  }
  return true;
}

int FullAccrual(const PositionHistory& history) {
  int first = history.GetLength() - 1;
  while (first > 0 && history.GetPositionAt(first).GetRule50Ply() > 0) --first;
  int accrual = 0;
  for (int i = first; i < history.GetLength(); ++i) {
    accrual = AddOwnMobility(history.GetPositionAt(i), -accrual);
  }
  return accrual;
}

std::vector<RankedMove> RankRootMoves(const PositionHistory& history,
                                      const MoveList& moves) {
  const Position& pos = history.Last();
  if (CountPieces(pos) > Cardinality() ||
      !pos.GetBoard().castlings().no_legal_castle()) {
    return {};
  }
  const int accrual = FullAccrual(history);

  std::vector<RankedMove> result;
  for (const Move move :
       moves.empty() ? pos.GetBoard().GenerateLegalMoves() : moves) {
    const Position next(pos, move);
    const RmobPosition position = ToRmob(next);
    int score;
    int distance;
    if (!rmob_probe_seasoned(&position,
                             next.GetRule50Ply() == 0 ? 0 : -accrual, &score,
                             &distance)) {
      return {};
    }
    score = -score;
    distance = score == accrual ? 0 : distance + (score > 0);
    result.push_back({move, score, distance});
  }

  // If nobody makes progress the accrual stands, so with equal scores the side
  // which gets more than the accrual wants the shortest distance, and the other
  // the longest.
  std::stable_sort(result.begin(), result.end(),
                   [accrual](const RankedMove& a, const RankedMove& b) {
                     if (a.score != b.score) return a.score > b.score;
                     if (a.score == accrual) return false;
                     return a.score > accrual ? a.distance < b.distance
                                              : a.distance > b.distance;
                   });
  return result;
}

std::optional<int> FinalScore(const PositionHistory& history) {
  const Position& pos = history.Last();
  if (pos.GetBoard().GenerateLegalMoves().empty()) {
    return pos.GetBoard().IsUnderCheck() ? -kScoreMate : -kScoreStalemate;
  }
  if (pos.GetRepetitions() >= 2) return pos.GetAccrual();
  if (HasRule50(pos) && pos.GetRule50Ply() >= 100) return pos.GetAccrual();
  return std::nullopt;
}

std::string ScoreToString(int score) {
  if (score == 0) return "draw";
  const int twice_g = kScoreMate - std::abs(score);
  return std::string(score < 0 ? "-G" : "G") + std::to_string(twice_g / 2) +
         (twice_g % 2 ? ".5" : "");
}

}  // namespace lczero::rmob
