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

// What a class is worth for the side to move, from -1 to 1: 2^(-2G) for a score.
// With a komi it is won, equal or lost. @komi is in quarters of G: if it is
// positive the side to move has to secure better, if it is negative the other
// side has to, and 0 is no komi. The scores of the class of G6 or more are not
// known: from a komi of G6 they are worth 0, below it they are not enough.
constexpr float ScoreClassValue(int score_class, int komi) {
  if (score_class > kNoScoreClass) {
    return -ScoreClassValue(kScoreClasses - 1 - score_class, -komi);
  }
  if (score_class == 0) return 1.0f;  // Mate, whatever the komi is.
  if (komi == 0) {
    return score_class == kNoScoreClass ? 0.0f : 1.0f / (1 << score_class);
  }
  // The side which doesn't have to secure anything wins with any score.
  if (score_class == kNoScoreClass) {
    if (komi >= 2 * kNoScoreClass || komi <= -2 * kNoScoreClass) return 0.0f;
    return komi > 0 ? -1.0f : 1.0f;
  }
  if (komi < 0) return 1.0f;
  const int g = 2 * score_class;
  return g < komi ? 1.0f : g == komi ? 0.0f : -1.0f;
}

// Turns the probabilities of the classes into a WDL with the value of the
// scores: a score is worth W = 2^(-2G) and D for the rest. In normal chess
// (@active is false) only the mates count, everything else is a draw.
template <typename T>
void ScoresToWDL(const T* probabilities, bool active, int komi, float* w,
                 float* d, float* l) {
  *w = *l = 0.0f;
  float total = 0.0f;
  for (int i = 0; i < kScoreClasses; ++i) {
    const float p = probabilities[i];
    total += p;
    if (!active && i != 0 && i != kScoreClasses - 1) continue;
    const float value = ScoreClassValue(i, komi);
    if (value > 0.0f) *w += value * p;
    if (value < 0.0f) *l -= value * p;
  }
  *d = total - *w - *l;
}

// What the scores are worth on average in the games without a mate, and how
// much of them is still a draw.
struct WithoutMate {
  float value = 0.0f;
  float draw = 1.0f;
};

template <typename T>
WithoutMate ScoresWithoutMate(const T* probabilities, int komi) {
  float total = 0.0f;
  float value = 0.0f;
  float decided = 0.0f;
  for (int i = 1; i < kScoreClasses - 1; ++i) {
    const float p = probabilities[i];
    const float v = ScoreClassValue(i, komi);
    total += p;
    value += v * p;
    decided += (v < 0.0f ? -v : v) * p;
  }
  if (total <= 1e-6f) return {};
  return {value / total, 1.0f - decided / total};
}

// The accrual as an input of a network: 1 is a mate, 0 is G6 or nothing.
constexpr float AccrualInput(int accrual) {
  const int c = ScoreClass(accrual);
  return static_cast<float>(kNoScoreClass - c) / kNoScoreClass;
}

}  // namespace lczero::rmob
