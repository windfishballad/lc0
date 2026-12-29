/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2024 The LCZero Authors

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

#include "neural/blend.h"

#include <gtest/gtest.h>

#include <vector>

#include "rmob/accrual.h"

namespace lczero {
namespace {

EvalResult Blended(const BlendWeights& weights, float g) {
  EvalResult main{.q = 0.3f, .d = 0.5f, .m = 40.0f, .e = 0.0f, .p = {0.8f, 0.2f}};
  const EvalResult rmob{
      .q = -0.1f, .d = 0.6f, .m = 9.0f, .e = 0.0f, .p = {0.4f, 0.6f}};
  BlendResults(weights, rmob, {.value = g}, false, main.AsPtr());
  return main;
}

TEST(Blend, WithoutWeightsIsTheMainNetwork) {
  const auto r = Blended({0.0f, 0.0f, 0.0f}, 0.4f);
  EXPECT_FLOAT_EQ(r.q, 0.3f);
  EXPECT_FLOAT_EQ(r.d, 0.5f);
  EXPECT_FLOAT_EQ(r.m, 40.0f);
  EXPECT_FLOAT_EQ(r.p[0], 0.8f);
}

TEST(Blend, AllTheWeightIsTheOtherNetwork) {
  const auto r = Blended({1.0f, 1.0f, 1.0f}, 0.4f);
  EXPECT_FLOAT_EQ(r.q, -0.1f);
  EXPECT_FLOAT_EQ(r.d, 0.6f);
  EXPECT_FLOAT_EQ(r.p[0], 0.4f);
  EXPECT_FLOAT_EQ(r.p[1], 0.6f);
}

TEST(Blend, Weights) {
  // Conceding 0.2 in the games without a mate: 0.3 - 0.5 * 0.2 = 0.2, with
  // D = 0.5 * 0.8 = 0.4. Then a quarter of the other network.
  const auto r = Blended({0.25f, 0.25f, 1.0f}, -0.2f);
  EXPECT_NEAR(r.q, 0.75 * 0.2 - 0.25 * 0.1, 1e-6);
  EXPECT_NEAR(r.d, 0.75 * 0.4 + 0.25 * 0.6, 1e-6);
  EXPECT_NEAR(r.p[0], 0.7, 1e-6);
  EXPECT_NEAR(r.p[0] + r.p[1], 1.0, 1e-6);
}

TEST(Blend, StaysAProbability) {
  for (const float g : {-0.5f, 0.0f, 0.5f}) {
    for (const float draw : {0.0f, 1.0f, 2.0f}) {
      const auto r = Blended({0.5f, 0.3f, draw}, g);
      EXPECT_GE(r.d, 0.0f);
      EXPECT_LE(std::abs(r.q) + r.d, 1.0f + 1e-6f);
    }
  }
}

TEST(Blend, ValueWithoutMate) {
  std::vector<float> p(rmob::kScoreClasses, 0.0f);
  EXPECT_EQ(rmob::ScoresWithoutMate(p.data(), 0).value, 0.0f);
  p[0] = 0.5f;                       // Mate.
  p[rmob::kScoreClasses - 1] = 0.1f;  // Mated.
  p[1] = 0.1f;                       // Stalemate, 1/2.
  p[rmob::kScoreClasses - 1 - 2] = 0.1f;  // G1 conceded, -1/4.
  p[rmob::kNoScoreClass] = 0.2f;
  EXPECT_NEAR(rmob::ScoresWithoutMate(p.data(), 0).value, (0.05 - 0.025) / 0.4, 1e-6);
  // The same value as the WDL, split between the mates and the rest.
  float w, d, l;
  rmob::ScoresToWDL(p.data(), true, 0, &w, &d, &l);
  EXPECT_NEAR(w - l, 0.4 + 0.4 * rmob::ScoresWithoutMate(p.data(), 0).value, 1e-6);
}

TEST(Blend, Sharpening) {
  // Nothing without a ratio, and extreme values stay as they are.
  float q = 0.3f, d = 0.5f;
  SharpenWDL({}, &q, &d);
  EXPECT_EQ(q, 0.3f);
  EXPECT_EQ(d, 0.5f);
  q = 1.0f, d = 0.0f;
  SharpenWDL({.ratio = 0.25f}, &q, &d);
  EXPECT_EQ(q, 1.0f);
  // An equal position: W = 0.2 is 1 / (1 + e^(1/s)), 1/s = ln 4. With a quarter
  // of s, W = 1 / (1 + 4^4).
  q = 0.0f, d = 0.6f;
  SharpenWDL({.ratio = 0.25f}, &q, &d);
  EXPECT_NEAR(q, 0.0f, 1e-5);
  EXPECT_NEAR(d, 1.0f - 2.0f / 257.0f, 1e-4);
  // A nearly won one becomes even better.
  q = 0.7f, d = 0.28f;
  SharpenWDL({.ratio = 0.5f}, &q, &d);
  EXPECT_GT(q, 0.7f);
  EXPECT_LE(q + d, 1.0f);
}

TEST(Blend, Komi) {
  std::vector<float> p(rmob::kScoreClasses, 0.0f);
  p[0] = 0.5f;   // Mate, only for the network of the scores.
  p[1] = 0.1f;   // Stalemate.
  p[4] = 0.05f;  // G2.
  p[7] = 0.15f;  // G3.5.
  p[rmob::kNoScoreClass] = 0.1f;
  p[rmob::kScoreClasses - 1 - 2] = 0.1f;  // G1 conceded.
  auto blended = [&](int komi) {
    EvalResult main{.q = 0.3f, .d = 0.6f, .m = 0.0f, .e = 0.0f, .p = {}};
    BlendResults({0.0f, 0.0f, 0.5f}, EvalResult{},
                 rmob::ScoresWithoutMate(p.data(), komi), true, main.AsPtr());
    return main;
  };
  // Komi 2.25 to give: better in 0.3 of the 1/2 without a mate, worse in 0.7.
  EXPECT_NEAR(blended(9).q, 0.3 + 0.6 * (0.3 - 0.7), 1e-6);
  EXPECT_NEAR(blended(9).d, 0.0, 1e-6);
  // Komi 3.5 is exactly one of the scores: 0.3 of draws.
  EXPECT_NEAR(blended(14).q, 0.3 + 0.6 * (0.3 - 0.4), 1e-6);
  EXPECT_NEAR(blended(14).d, 0.6 * 0.3, 1e-6);
  // Only a mate is enough.
  EXPECT_NEAR(blended(1).q, 0.3 - 0.6, 1e-6);
  // The other side gives 0.75: it can't do better than G1.
  EXPECT_NEAR(blended(-3).q, 0.3 + 0.6, 1e-6);
  EXPECT_NEAR(blended(-5).q, 0.3 + 0.6 * (0.8 - 0.2), 1e-6);
}

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
