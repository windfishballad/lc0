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

#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chess/position.h"
#include "rmob/accrual.h"

namespace lczero {
class SyzygyTablebase;
}

// Reset mobility: if there is no mate, leave the opponent with as few legal
// moves as possible. A result of G is worth 0.5 + 0.5 * 2^(-2G) points, so its Q
// is 2^(-2G): 1 for a mate, 0.5 for a stalemate, 0.25 for G1...
//
// The tablebases and the settings are global, as in the engine there is only
// one search at a time. They must not be changed during a search. Everything
// here gives the normal rules of chess unless reset mobility is active, whether
// there are tablebases or not.
namespace lczero::rmob {

// Opens the tables of a list of folders separated by ':'. Returns the number of
// pieces of the largest table, 0 if there is none.
int LoadTablebases(const std::string& paths);

// Settings for the next search. If it isn't @active, it plays normal chess and
// the tablebases are not used. @komi is in quarters of G, 0 if there is none.
// Returns whether anything changed: the values of an old tree are wrong then.
bool Configure(bool active, int probe_limit, int komi);

// Whether the search plays for reset mobility, with or without tablebases.
bool IsActive();
// Largest number of pieces of the tablebases in use, 0 without them.
int Cardinality();

// With a komi, White wins if it has secured a better reset mobility than the
// komi, draws if it is equal, and loses otherwise. If it is negative, Black has
// to secure better, and White wins otherwise.
int Komi();
// The same for the side to move: positive if it has to secure better.
int KomiToMove(const Position& pos);

// Reads a komi, for instance 3.75, G3.75 or -3.75, in quarters of G. Returns
// false if it isn't valid.
bool ParseKomi(std::string_view text, int* komi);

// There is no 50-move rule in positions covered by the tablebases.
bool HasRule50(const Position& pos);

// Result and WL for one of the sides. A draw is worth something with reset
// mobility: WL is then between -0.5 and 0.5, and its D is 1 - |WL|.
struct Outcome {
  // WHITE_WON is a win for this side, whatever its color, as in the nodes.
  GameResult result = GameResult::DRAW;
  float wl = 0.0f;
  // No negative zero.
  Outcome operator-() const { return {-result, 0.0f - wl}; }
};

// All of these are from the point of view of the side to move.
// Of a reset mobility score.
Outcome ScoreOutcome(int score, bool black_to_move);
// Of a stalemate: the side to move has no legal move.
Outcome StalematedOutcome(const Position& pos);
// Of a repetition or a draw by the 50-move rule: the accrual stands.
Outcome AccrualOutcome(const Position& pos);

// What tablebases know about a position.
struct TablebaseInfo {
  enum Kind { kUnknown, kTerminal, kRange };
  Kind kind = kUnknown;
  // From reset mobility tablebases rather than from Syzygy ones.
  bool is_rmob = false;
  // If it is terminal, for the side to move.
  Outcome outcome = {};
  // If it is a range, bounds for the side to move. DRAW means here anything up
  // to a stalemate: the draws are not all equal, so they have to be searched.
  GameResult lower = GameResult::BLACK_WON;
  GameResult upper = GameResult::WHITE_WON;
};
// @syzygy can be nullptr.
TablebaseInfo ProbeTablebases(const Position& pos, SyzygyTablebase* syzygy);

// Number of plies to the outcome of a position with a terminal value from the
// reset mobility tablebases, -1 if it isn't known.
int ProbeDistance(const Position& pos);

// Largest |WL| of a draw: 0.5 with reset mobility, 0 with the normal rules or
// with a komi.
float MaxDrawWL();

// Limits a value to the bounds of its node, both for the same side. Without
// reset mobility it does nothing.
template <typename T>
void ClampToBounds(GameResult lower, GameResult upper, T* wl) {
  if (!IsActive()) return;
  // Zero with a komi.
  const float limit = MaxDrawWL();
  auto to_wl = [](GameResult result, float draw) {
    return result == GameResult::WHITE_WON   ? 1.0f
           : result == GameResult::BLACK_WON ? -1.0f
                                             : draw;
  };
  *wl = std::clamp<T>(*wl, to_wl(lower, -limit), to_wl(upper, limit));
}

// For the backup: @wl is the new value of a descendant which had given
// @wl - @wl_delta before. Limits both.
template <typename T>
void ClampBackup(GameResult lower, GameResult upper, T* wl, T* wl_delta) {
  T old_wl = *wl - *wl_delta;
  const T unclamped = *wl;
  const T unclamped_old = old_wl;
  ClampToBounds(lower, upper, wl);
  ClampToBounds(lower, upper, &old_wl);
  if (*wl != unclamped || old_wl != unclamped_old) *wl_delta = *wl - old_wl;
}

// Root moves worth searching according to the Syzygy tablebases, all of them if
// it is empty. Unlike with the normal rules, the moves which draw are searched
// together. @decided is set if it is a win or a loss, so that these tablebases
// are not needed in the search. Returns false if they don't have the position.
bool SyzygyRootMoves(const PositionHistory& history, SyzygyTablebase* syzygy,
                     bool fast_play, MoveList* moves, bool* decided);

struct RankedMove {
  Move move;
  // For the side which plays the move.
  int score;
  // Distance to the outcome, in moves of the side which benefits from it.
  int distance;
};
// Ranks the root moves by score, then distance, the best first. The result is
// empty if the tablebases don't have all of them. If @moves is empty all the
// legal moves are ranked.
std::vector<RankedMove> RankRootMoves(const PositionHistory& history,
                                      const MoveList& moves);

// The accrual in the last position, including what the side to move concedes,
// without any limit on the number of legal moves.
int FullAccrual(const PositionHistory& history);

// Reset mobility score of a finished game for the side to move, nothing if it
// isn't finished. There is no draw by insufficient material, as the moves which
// remain count.
std::optional<int> FinalScore(const PositionHistory& history);

// For instance G1.5, or -G0.5 if it is conceded by the side to move.
std::string ScoreToString(int score);

}  // namespace lczero::rmob
