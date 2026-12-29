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
// it plays normal chess: nothing is computed then.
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

// Classes of the scores for the networks which predict the probability of each
// one. In this order, for the side to move: mate (0), stalemate (1), G1 to G5.5
// (2 to 11), G6 or more for any side and draws (12), then what is conceded, from
// -G5.5 (13) to -G1 (22), stalemated (23) and mated (24).
constexpr int kScoreClasses = 25;
constexpr int kNoScoreClass = 12;

constexpr int ScoreClass(int score) {
  const int twice_g = kScoreMate - (score < 0 ? -score : score);
  if (score == 0 || twice_g >= kNoScoreClass) return kNoScoreClass;
  return score > 0 ? twice_g : kScoreClasses - 1 - twice_g;
}

// Turns the probabilities of the classes into a WDL with the value of the
// scores: a score is worth W = 2^(-2G) and D for the rest. In normal chess
// (@active is false) only the mates count, everything else is a draw.
template <typename T>
void ScoresToWDL(const T* probabilities, bool active, float* w, float* d,
                 float* l) {
  *w = *l = 0.0f;
  float total = probabilities[kNoScoreClass];
  float value = 1.0f;
  for (int i = 0; i < kNoScoreClass; ++i, value *= 0.5f) {
    const float ours = probabilities[i];
    const float theirs = probabilities[kScoreClasses - 1 - i];
    if (active || i == 0) {
      *w += value * ours;
      *l += value * theirs;
    }
    total += ours + theirs;
  }
  *d = total - *w - *l;
}

// What the scores are worth on average in the games without a mate.
template <typename T>
float ValueWithoutMate(const T* probabilities) {
  float total = probabilities[kNoScoreClass];
  float sum = 0.0f;
  float value = 0.5f;
  for (int i = 1; i < kNoScoreClass; ++i, value *= 0.5f) {
    const float ours = probabilities[i];
    const float theirs = probabilities[kScoreClasses - 1 - i];
    sum += value * (ours - theirs);
    total += ours + theirs;
  }
  return total > 1e-6f ? sum / total : 0.0f;
}

// The accrual as an input of a network: 1 is a mate, 0 is G6 or nothing.
constexpr float AccrualInput(int accrual) {
  const int c = ScoreClass(accrual);
  return static_cast<float>(kNoScoreClass - c) / kNoScoreClass;
}

}  // namespace lczero::rmob
