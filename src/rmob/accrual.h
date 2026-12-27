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

#include <atomic>
#include <cstdlib>

// Reset mobility scores and accruals. This is only what positions need to keep
// track of the accrual, the rest is in rmob.h.
//
// A score s is from the point of view of the side to move: +-127 is a mate,
// +-126 a stalemate, and more generally G = (127 - |s|) / 2, secured by the
// side to move if s > 0 and conceded if s < 0. 0 is a draw without any reset
// mobility.
//
// The accrual is the best reset mobility secured by either side since the last
// capture or pawn move, on the same scale.
namespace lczero::rmob {

constexpr int kScoreMate = 127;
constexpr int kScoreStalemate = 126;

// Without a komi the accruals tracked in the search are G1 to G5.5, as the
// others are worth nearly nothing.
constexpr int kDefaultTrackedMobility = 5;
// The tablebases only know accruals below this number of legal moves.
constexpr int kMaxTrackedMobility = 63;

// Largest number of legal moves for which positions track the accrual. 0 if
// there are no reset mobility tablebases: nothing is computed then.
inline std::atomic<int> g_tracked_mobility{0};
inline int TrackedMobility() {
  return g_tracked_mobility.load(std::memory_order_relaxed);
}

// Accrual including what the side to move concedes with @count legal moves (not
// counting en passant captures, as in the tablebases).
constexpr int AddMobility(int accrual, int count, bool in_check) {
  const int conceded = kScoreMate - 2 * count - !in_check;
  return conceded > (accrual < 0 ? -accrual : accrual) ? -conceded : accrual;
}

}  // namespace lczero::rmob
