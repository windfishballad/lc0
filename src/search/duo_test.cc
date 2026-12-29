#include "search/duo.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <thread>

#include "rmob/rmob.h"

namespace lczero {
namespace duo {
namespace {

uint64_t KeyOf(const std::string& fen) {
  PositionHistory history;
  history.Reset(Position::FromFen(fen));
  return PositionKey(history.Last(),
                     history.Last().GetBoard().GenerateLegalMoves());
}

// The keys are what Stockfish prints with the command d.
TEST(Duo, Keys) {
  EXPECT_EQ(KeyOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
            0x292A05C4AF8F11AFULL);
  // En passant.
  EXPECT_EQ(KeyOf("8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1"), 0x57B92D93A175625DULL);
}

// Games with the keys of all their positions, three lines for each. For reset
// mobility also with the folder of its tables, and the komi in quarters of G.
TEST(Duo, KeysOfGames) {
  const char* path = std::getenv("LC0_TEST_DUO_KEYS");
  if (!path) GTEST_SKIP();
  std::ifstream file(path);
  ASSERT_TRUE(file.good());
  if (const char* tables = std::getenv("LC0_TEST_RMOB_PATH")) {
    const char* komi = std::getenv("LC0_TEST_DUO_KOMI");
    ASSERT_GT(rmob::LoadTablebases(tables), 0);
    rmob::Configure(true, 6, komi ? std::atoi(komi) : 0);
  }
  std::string fen, moves, keys;
  int count = 0;
  while (std::getline(file, fen) && std::getline(file, moves) &&
         std::getline(file, keys)) {
    PositionHistory history;
    history.Reset(Position::FromFen(
        fen == "startpos" ? std::string(ChessBoard::kStartposFen) : fen));
    std::istringstream m(moves), k(keys);
    std::string key, move;
    while (k >> key) {
      const ChessBoard& board = history.Last().GetBoard();
      ASSERT_EQ(PositionKey(history.Last(), board.GenerateLegalMoves()),
                std::stoull(key, nullptr, 16))
          << BoardToFen(board);
      ++count;
      if (m >> move) history.Append(board.ParseMove(move));
    }
  }
  EXPECT_GT(count, 0);
}

TEST(Duo, Moves) {
  const auto encode = [](const char* fen, const char* move) {
    const Position position = Position::FromFen(fen);
    return EncodeMove(position.GetBoard().ParseMove(move),
                      position.IsBlackToMove());
  };
  const char* kWhite = "r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1";
  const char* kBlack = "r3k2r/8/8/8/3Pp3/8/1p6/R3K2R b KQkq d3 0 1";
  EXPECT_EQ(encode(kWhite, "a1b1"), (0 << 6) | 1);
  EXPECT_EQ(encode(kWhite, "e1g1"), (3 << 14) | (4 << 6) | 7);
  EXPECT_EQ(encode(kWhite, "e1c1"), (3 << 14) | (4 << 6) | 0);
  EXPECT_EQ(encode(kWhite, "e5d6"), (2 << 14) | (36 << 6) | 43);
  EXPECT_EQ(encode(kWhite, "b7a8n"), (1 << 14) | (49 << 6) | 56);
  EXPECT_EQ(encode(kWhite, "b7b8b"), (1 << 14) | (1 << 12) | (49 << 6) | 57);
  EXPECT_EQ(encode(kWhite, "b7b8r"), (1 << 14) | (2 << 12) | (49 << 6) | 57);
  EXPECT_EQ(encode(kWhite, "b7b8q"), (1 << 14) | (3 << 12) | (49 << 6) | 57);
  EXPECT_EQ(encode(kBlack, "e8g8"), (3 << 14) | (60 << 6) | 63);
  EXPECT_EQ(encode(kBlack, "e4d3"), (2 << 14) | (28 << 6) | 19);
  EXPECT_EQ(encode(kBlack, "b2a1q"), (1 << 14) | (3 << 12) | (9 << 6) | 0);
}

TEST(Duo, Table) {
  const std::string name = "test-" + std::to_string(getpid());
  Lc0Table writer, reader;
  EXPECT_FALSE(reader.Open(name));
  ASSERT_TRUE(writer.Create(name, 1));
  ASSERT_TRUE(reader.Open(name));
  Lc0Data data{100.5f, -0.25f, {1, 2, 3, 0}, {40000, 20000, 5535, 0}}, found;
  writer.Write(1234567, data, 1);
  ASSERT_TRUE(reader.Probe(1234567, &found));
  EXPECT_EQ(found.visits, 100.5f);
  EXPECT_NEAR(found.q, -0.25f, 1e-4f);
  EXPECT_EQ(found.moves[2], 3);
  EXPECT_EQ(found.shares[1], 20000);
  EXPECT_FALSE(reader.Probe(1234568, &found));
  EXPECT_TRUE(reader.MayHave(1234567));
  EXPECT_FALSE(reader.MayHave(1234568));
  // Another node with less visits, then a more recent search.
  data.visits = 50;
  writer.Write(1234567, data, 1);
  ASSERT_TRUE(reader.Probe(1234567, &found));
  EXPECT_EQ(found.visits, 100.5f);
  writer.Write(1234567, data, 2);
  ASSERT_TRUE(reader.Probe(1234567, &found));
  EXPECT_EQ(found.visits, 50.0f);

  // Half written entries must not be read: here everything depends on the key.
  // The moves and the shares are not the same, or they would hide each other in
  // the check.
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 300000; ++i) {
        const uint64_t key = (i * 7 + t) % 50 * 2 + 2;
        const auto x = static_cast<uint16_t>(key * 40503);
        const auto y = static_cast<uint16_t>(key * 30011);
        Lc0Data d;
        if (t < 2) {
          writer.Write(key, {float(x + i % 3), 0, {x, y}, {y, x}}, 3);
        } else if (reader.Probe(key, &d)) {
          EXPECT_EQ(d.moves[0], x);
          EXPECT_EQ(d.shares[1], x);
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  // A full filter starts again, the table stays.
  writer.NewSearch();
  EXPECT_TRUE(reader.MayHave(1234567));
  for (uint64_t key = 1; key < 20000000; ++key) {
    writer.Write(key * 0x9e3779b97f4a7c15ULL, data, 3);
  }
  writer.Write(7654321, data, 9);
  writer.NewSearch();
  EXPECT_FALSE(reader.MayHave(7654321));
  EXPECT_TRUE(reader.Probe(7654321, &found));
  writer.Write(7654321, data, 9);
  EXPECT_TRUE(reader.MayHave(7654321));
  writer.Clear();
  EXPECT_FALSE(reader.MayHave(7654321));
  EXPECT_FALSE(reader.Probe(1234567, &found));
  writer.Close();
  EXPECT_FALSE(reader.Open(name));
}

}  // namespace
}  // namespace duo
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
