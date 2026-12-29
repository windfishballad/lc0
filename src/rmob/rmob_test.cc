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

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <optional>
#include <random>
#include <vector>

#include "syzygy/syzygy.h"

namespace lczero {
namespace {

// The tests which need tablebases use the folders of these variables.
const char* RmobPath() { return std::getenv("LC0_TEST_RMOB_PATH"); }
const char* SyzygyPath() { return std::getenv("LC0_TEST_SYZYGY_PATH"); }

class RmobTablebaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!RmobPath()) GTEST_SKIP() << "LC0_TEST_RMOB_PATH is not set";
    ASSERT_GE(rmob::LoadTablebases(RmobPath()), 4);
    rmob::Configure(true, 4, 0);
  }
  void TearDown() override {
    rmob::LoadTablebases("");
    rmob::Configure(false, 0, 0);
  }
};

int CountMoves(const Position& pos) {
  int count = 0;
  for (const Move move : pos.GetBoard().GenerateLegalMoves()) {
    if (!move.is_en_passant()) ++count;
  }
  return count;
}

TEST(Rmob, AccrualInRandomGames) {
  rmob::g_tracked_mobility = rmob::kDefaultTrackedMobility;
  std::mt19937 rng(1);
  int seen[2 * rmob::kScoreMate + 1] = {};
  for (int game = 0; game < 400; ++game) {
    PositionHistory history;
    // Few pieces, so that there are few moves.
    history.Reset(Position::FromFen(
        game % 4 == 0   ? ChessBoard::kStartposFen
        : game % 4 == 1 ? "8/8/8/3k4/8/3K4/3Q4/8 w - - 0 1"
        : game % 4 == 2 ? "7k/8/6K1/8/2p5/8/1P6/5R2 w - - 0 1"
                        : "4k3/p6p/8/8/8/8/P6P/R3K2R b KQ - 0 1"));
    int expected = 0;
    for (int ply = 0; ply < 150; ++ply) {
      const Position& pos = history.Last();
      expected = ply == 0 || pos.GetRule50Ply() == 0 ? 0 : -expected;
      const MoveList moves = pos.GetBoard().GenerateLegalMoves();
      const int count = CountMoves(pos);
      if (!moves.empty() && count > 0 &&
          count <= rmob::kDefaultTrackedMobility) {
        const int conceded = rmob::kScoreMate - 2 * count -
                             (pos.GetBoard().IsUnderCheck() ? 0 : 1);
        if (conceded > std::abs(expected)) expected = -conceded;
      }
      if (moves.empty()) break;
      ASSERT_EQ(pos.GetAccrual(), expected) << PositionToFen(pos);
      ++seen[expected + rmob::kScoreMate];
      history.Append(moves[rng() % moves.size()]);
    }
  }
  // All the accruals up to G5.5 for the moves counted.
  for (int count = 1; count <= rmob::kDefaultTrackedMobility; ++count) {
    EXPECT_GT(seen[2 * count], 0) << count;
    EXPECT_GT(seen[2 * count + 1], 0) << count;
  }
  rmob::g_tracked_mobility = 0;
}

TEST(Rmob, ScoreClasses) {
  EXPECT_EQ(rmob::ScoreClass(rmob::kScoreMate), 0);
  EXPECT_EQ(rmob::ScoreClass(rmob::kScoreStalemate), 1);
  EXPECT_EQ(rmob::ScoreClass(rmob::kScoreMate - 11), 11);  // G5.5
  EXPECT_EQ(rmob::ScoreClass(rmob::kScoreMate - 12), rmob::kNoScoreClass);
  EXPECT_EQ(rmob::ScoreClass(1), rmob::kNoScoreClass);
  EXPECT_EQ(rmob::ScoreClass(0), rmob::kNoScoreClass);
  EXPECT_EQ(rmob::ScoreClass(-rmob::kScoreMate + 12), rmob::kNoScoreClass);
  EXPECT_EQ(rmob::ScoreClass(-rmob::kScoreMate + 11), 13);
  EXPECT_EQ(rmob::ScoreClass(-rmob::kScoreMate), 24);
  EXPECT_EQ(rmob::AccrualInput(0), 0.0f);
  EXPECT_EQ(rmob::AccrualInput(rmob::kScoreMate - 11), 1.0f / 12);
  EXPECT_EQ(rmob::AccrualInput(-rmob::kScoreStalemate), -11.0f / 12);
  // Each class alone has the value of its score.
  for (int score = -rmob::kScoreMate; score <= rmob::kScoreMate; ++score) {
    const int c = rmob::ScoreClass(score);
    float p[rmob::kScoreClasses] = {};
    p[c] = 1.0f;
    float w, d, l;
    rmob::ScoresToWDL(p, true, 0, &w, &d, &l);
    const float wl = c == rmob::kNoScoreClass ? 0.0f : rmob::ScoreOutcome(score, false).wl;
    EXPECT_FLOAT_EQ(w - l, wl) << score;
    EXPECT_FLOAT_EQ(d, 1.0f - std::abs(wl)) << score;
  }
}

TEST_F(RmobTablebaseTest, FinalScore) {
  auto score = [](const char* fen, std::vector<const char*> moves = {}) {
    PositionHistory history;
    history.Reset(Position::FromFen(fen));
    for (const char* move : moves) {
      history.Append(history.Last().GetBoard().ParseMove(move));
    }
    return rmob::FinalScore(history);
  };
  EXPECT_EQ(score("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1"), -rmob::kScoreMate);
  EXPECT_EQ(score("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1"), -rmob::kScoreStalemate);
  // Lone kings go on.
  EXPECT_EQ(score("k7/8/1K6/8/8/8/8/8 b - - 0 1"), std::nullopt);
  // No 50-move rule with 5 pieces.
  EXPECT_EQ(score("k7/8/1K6/8/8/8/8/8 b - - 120 90"), std::nullopt);
  EXPECT_NE(score("k7/pppp4/8/8/8/8/PPPP4/K7 b - - 100 90"), std::nullopt);
  EXPECT_EQ(score("k7/pppp4/8/8/8/8/PPPP4/K7 b - - 99 90"), std::nullopt);
  // The black king only has one move in the corner and is not in check, so
  // White has secured G1.5 when the position is repeated twice.
  const char* corner = "k7/8/1K6/8/8/8/8/8 b - - 0 1";
  EXPECT_EQ(score(corner, {"a8b8", "b6a6", "b8a8", "a6b6"}), std::nullopt);
  EXPECT_EQ(score(corner, {"a8b8", "b6a6", "b8a8", "a6b6", "a8b8", "b6a6",
                           "b8a8", "a6b6"}),
            -rmob::kScoreMate + 3);
}

TEST(Rmob, ParseKomi) {
  int komi;
  EXPECT_TRUE(rmob::ParseKomi("3.75", &komi));
  EXPECT_EQ(komi, 15);
  EXPECT_TRUE(rmob::ParseKomi("-G0.25", &komi));
  EXPECT_EQ(komi, -1);
  EXPECT_TRUE(rmob::ParseKomi("0", &komi));
  EXPECT_EQ(komi, 0);
  for (const char* text : {"", "-", "x", "3.7", "64", "1e1", "--1", "1.2.3"}) {
    EXPECT_FALSE(rmob::ParseKomi(text, &komi)) << text;
  }
}

TEST(Rmob, ScoresWithKomi) {
  // Each class alone has the result of its score with the rules of the search.
  for (int komi = -23; komi <= 23; ++komi) {
    if (komi == 0) continue;
    rmob::Configure(true, 6, komi);
    for (const char* fen : {"4k3/8/8/8/8/8/8/4K3 w - - 0 1",
                            "4k3/8/8/8/8/8/8/4K3 b - - 0 1"}) {
      const Position pos = Position::FromFen(fen);
      for (int score = -rmob::kScoreMate; score <= rmob::kScoreMate; ++score) {
        float p[rmob::kScoreClasses] = {};
        p[rmob::ScoreClass(score)] = 1.0f;
        float w, d, l;
        rmob::ScoresToWDL(p, true, rmob::KomiToMove(pos), &w, &d, &l);
        // From the side to move, as the score is.
        const float wl = rmob::ScoreOutcome(score, pos.IsBlackToMove()).wl;
        EXPECT_EQ(w - l, wl) << fen << " komi " << komi << " score " << score;
        EXPECT_EQ(d, wl == 0.0f ? 1.0f : 0.0f);
      }
    }
  }
  rmob::Configure(false, 0, 0);
}

TEST(Rmob, DrawsAreEqualInNormalChess) {
  // A mate, a stalemate, G1 conceded, and other draws.
  float p[rmob::kScoreClasses] = {0.1f, 0.4f};
  p[22] = 0.2f;
  p[rmob::kNoScoreClass] = 0.3f;
  float w, d, l;
  rmob::ScoresToWDL(p, true, 0, &w, &d, &l);
  EXPECT_NEAR(w, 0.3f, 1e-6);
  EXPECT_NEAR(l, 0.05f, 1e-6);
  rmob::ScoresToWDL(p, false, 0, &w, &d, &l);
  EXPECT_NEAR(w, 0.1f, 1e-6);
  EXPECT_NEAR(d, 0.9f, 1e-6);
  EXPECT_EQ(l, 0.0f);
}

TEST(Rmob, ActiveWithoutTablebases) {
  EXPECT_TRUE(rmob::Configure(true, 6, 0));
  EXPECT_FALSE(rmob::Configure(true, 6, 0));
  EXPECT_TRUE(rmob::IsActive());
  EXPECT_EQ(rmob::Cardinality(), 0);
  EXPECT_EQ(rmob::TrackedMobility(), rmob::kDefaultTrackedMobility);
  const Position stalemate =
      Position::FromFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 90");
  EXPECT_TRUE(rmob::HasRule50(stalemate));
  EXPECT_EQ(rmob::StalematedOutcome(stalemate).wl, -0.5f);
  EXPECT_EQ(rmob::MaxDrawWL(), 0.5f);
  // The komi doesn't need them either.
  EXPECT_TRUE(rmob::Configure(true, 6, 15));
  EXPECT_EQ(rmob::Komi(), 15);
  // Back to normal chess, where the komi has no meaning.
  EXPECT_TRUE(rmob::Configure(false, 6, 15));
  EXPECT_FALSE(rmob::IsActive());
  EXPECT_EQ(rmob::Komi(), 0);
  EXPECT_EQ(rmob::TrackedMobility(), 0);
  EXPECT_EQ(rmob::StalematedOutcome(stalemate).wl, 0.0f);
  EXPECT_EQ(rmob::MaxDrawWL(), 0.0f);
}

TEST(Rmob, NormalChessWithoutTablebases) {
  const Position pos = Position::FromFen("7k/5Q2/6K1/8/8/8/8/8 b - - 120 90");
  EXPECT_FALSE(rmob::IsActive());
  EXPECT_TRUE(rmob::HasRule50(pos));
  EXPECT_EQ(rmob::StalematedOutcome(pos).wl, 0.0f);
  EXPECT_EQ(rmob::AccrualOutcome(pos).wl, 0.0f);
  EXPECT_EQ(rmob::ProbeTablebases(pos, nullptr).kind,
            rmob::TablebaseInfo::kUnknown);
  float wl = 0.9f;
  rmob::ClampToBounds(GameResult::DRAW, GameResult::DRAW, &wl);
  EXPECT_EQ(wl, 0.9f);
}

TEST_F(RmobTablebaseTest, Outcomes) {
  const Position stalemate =
      Position::FromFen("7k/5Q2/6K1/8/8/8/8/8 b - - 120 90");
  EXPECT_FALSE(rmob::HasRule50(stalemate));
  EXPECT_EQ(rmob::StalematedOutcome(stalemate).result, GameResult::DRAW);
  EXPECT_EQ(rmob::StalematedOutcome(stalemate).wl, -0.5f);
  EXPECT_EQ(rmob::ScoreOutcome(rmob::kScoreMate, false).wl, 1.0f);
  // G1 and G1.5.
  EXPECT_EQ(rmob::ScoreOutcome(rmob::kScoreMate - 2, false).wl, 0.25f);
  EXPECT_EQ(rmob::ScoreOutcome(3 - rmob::kScoreMate, false).wl, -0.125f);
  EXPECT_EQ(rmob::ScoreOutcome(0, false).wl, 0.0f);
  // More pieces than the limit.
  EXPECT_TRUE(rmob::HasRule50(Position::FromFen(ChessBoard::kStartposFen)));
}

TEST_F(RmobTablebaseTest, Komi) {
  auto result = [](int komi, int twice_g, bool black) {
    rmob::Configure(true, 4, komi);
    return rmob::ScoreOutcome(rmob::kScoreMate - twice_g, black).result;
  };
  // Komi 3.75 and 3.5, then -3.5 with a score of Black.
  EXPECT_EQ(result(15, 7, false), GameResult::WHITE_WON);
  EXPECT_EQ(result(15, 8, false), GameResult::BLACK_WON);
  EXPECT_EQ(result(14, 6, false), GameResult::WHITE_WON);
  EXPECT_EQ(result(14, 7, false), GameResult::DRAW);
  EXPECT_EQ(result(14, 8, false), GameResult::BLACK_WON);
  EXPECT_EQ(result(-14, 6, true), GameResult::WHITE_WON);
  EXPECT_EQ(result(-14, 8, true), GameResult::BLACK_WON);
  EXPECT_EQ(result(-14, 6, false), GameResult::WHITE_WON);
  // Black secures anything against a komi of White.
  EXPECT_EQ(result(15, 30, true), GameResult::WHITE_WON);
}

TEST_F(RmobTablebaseTest, TerminalAndRange) {
  // Queen against king: mate.
  const auto win =
      rmob::ProbeTablebases(Position::FromFen("8/8/8/2k5/8/8/3QK3/8 w - - 0 1"),
                            nullptr);
  EXPECT_EQ(win.kind, rmob::TablebaseInfo::kTerminal);
  EXPECT_TRUE(win.is_rmob);
  EXPECT_EQ(win.outcome.wl, 1.0f);
  // Bare kings are worth something.
  const auto kings = rmob::ProbeTablebases(
      Position::FromFen("8/8/8/2k5/8/8/3K4/8 w - - 0 1"), nullptr);
  EXPECT_EQ(kings.kind, rmob::TablebaseInfo::kTerminal);
  EXPECT_EQ(kings.outcome.result, GameResult::DRAW);

  if (!SyzygyPath()) GTEST_SKIP() << "LC0_TEST_SYZYGY_PATH is not set";
  SyzygyTablebase syzygy;
  ASSERT_TRUE(syzygy.init(SyzygyPath()));
  if (syzygy.max_cardinality() < 5) GTEST_SKIP() << "No 5-piece tables";
  auto probe = [&](const char* fen) {
    return rmob::ProbeTablebases(Position::FromFen(fen), &syzygy);
  };
  // A draw with 5 pieces, only the limit of a stalemate on both sides.
  const auto draw = probe("8/8/8/2kr4/8/8/3KBN2/8 w - - 0 1");
  EXPECT_EQ(draw.kind, rmob::TablebaseInfo::kRange);
  EXPECT_FALSE(draw.is_rmob);
  EXPECT_EQ(draw.lower, GameResult::DRAW);
  EXPECT_EQ(draw.upper, GameResult::DRAW);
  // A win is terminal.
  const auto syzygy_win = probe("8/8/8/2k5/8/8/3KQQ2/3r4 b - - 0 1");
  EXPECT_NE(syzygy_win.kind, rmob::TablebaseInfo::kUnknown);
}

TEST_F(RmobTablebaseTest, NormalChessDoesNotUseThem) {
  rmob::Configure(false, 4, 0);
  const Position kings = Position::FromFen("8/8/8/2k5/8/8/3K4/8 w - - 0 1");
  EXPECT_EQ(rmob::Cardinality(), 0);
  EXPECT_TRUE(rmob::HasRule50(kings));
  EXPECT_EQ(rmob::ProbeTablebases(kings, nullptr).kind,
            rmob::TablebaseInfo::kUnknown);
}

TEST_F(RmobTablebaseTest, RankRootMoves) {
  PositionHistory history;
  history.Reset(Position::FromFen("8/8/8/2k5/8/8/3QK3/8 w - - 0 1"));
  auto ranked = rmob::RankRootMoves(history, {});
  ASSERT_EQ(ranked.size(), 26u);
  EXPECT_EQ(ranked[0].score, rmob::kScoreMate);
  EXPECT_EQ(ranked[0].distance, 6);
  for (size_t i = 1; i < ranked.size(); ++i) {
    EXPECT_GE(ranked[i - 1].score, ranked[i].score);
  }
  // Too many pieces.
  history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  EXPECT_TRUE(rmob::RankRootMoves(history, {}).empty());
}

}  // namespace
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
