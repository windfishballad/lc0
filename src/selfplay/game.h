/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2021 The LCZero Authors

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

#include "chess/pgn.h"
#include "chess/position.h"
#include "chess/uciloop.h"
#include "neural/backend.h"
#include "search/classic/search.h"
#include "search/classic/stoppers/stoppers.h"
#include "trainingdata/trainingdata.h"
#include "utils/optionsparser.h"

namespace lczero {

struct SelfPlayLimits {
  std::int64_t visits = -1;
  std::int64_t playouts = -1;
  std::int64_t movetime = -1;

  std::unique_ptr<classic::ChainedSearchStopper> MakeSearchStopper() const;
};

struct PlayerOptions {
  using OpeningCallback = std::function<void(const Opening&)>;
  // Backend to use by the player.
  Backend* backend;
  // Callback when player moves.
  CallbackUciResponder::BestMoveCallback best_move_callback;
  // Callback when player outputs info.
  CallbackUciResponder::ThinkingCallback info_callback;
  // Callback when player discards a selected move due to low visits.
  OpeningCallback discarded_callback;
  // User options dictionary.
  const OptionsDict* uci_options;
  // Limits to use for every move.
  SelfPlayLimits search_limits;
};

// Plays a single game vs itself.
class SelfPlayGame {
 public:
  // Player options may point to the same network/cache/etc.
  // If shared_tree is true, search tree is reused between players.
  // (useful for training games). Otherwise the tree is separate for black
  // and white (useful i.e. when they use different networks).
  SelfPlayGame(PlayerOptions white, PlayerOptions black, bool shared_tree,
               const Opening& opening);

  // Populate command line options that it uses.
  static void PopulateUciParams(OptionsParser* options);
  static bool CanResign(const OptionsDict& options);

  // Starts the game and blocks until the game is finished. With reset mobility
  // the game stops when the tablebases know its score, unless
  // @rmob_playthrough is set: the rest is then played with their moves.
  void Play(int white_threads, int black_threads, bool training,
            SyzygyTablebase* syzygy_tb, bool enable_resign = true,
            bool rmob_playthrough = false);
  // Aborts the game currently played, doesn't matter if it's synchronous or
  // not.
  void Abort();

  // Number of ply used from the given opening.
  int GetStartPly() const { return start_ply_; }

  // Writes training data to a file.
  void WriteTrainingData(TrainingDataWriter* writer) const;

  // With reset mobility: returns the positions where a random move was a
  // blunder, each with the best move played instead, for another game to go on
  // from there. In the order of the game.
  std::vector<Opening> GetForks() const;
  // Gives the end of the fork number @idx, which corrects the training data of
  // the positions before it. Without it they get the value of the search.
  void SetForkResult(int idx, const SelfPlayGame& fork);
  // Options for the games which go on from a fork: no random moves, and the
  // opening is played until its end.
  static void SetForkOptions(OptionsDict* options);

  // With reset mobility everything but a mate is a draw, see GetRmobScore().
  GameResult GetGameResult() const { return game_result_; }
  // Reset mobility score of a finished game for White, nothing without reset
  // mobility.
  std::optional<int> GetRmobScore() const { return rmob_score_; }
  // Whether the game was stopped at the ply limit. Its result stays UNDECIDED,
  // unlike an aborted game it is still reported and its training data written.
  bool MaxGameLengthExceeded() const {
    return adjudicated_ && game_result_ == GameResult::UNDECIDED;
  }
  std::vector<Move> GetMoves() const;
  // Gets the eval which required the biggest swing up to get the final outcome.
  // Eval is the expected outcome in the range 0<->1.
  float GetWorstEvalForWinnerOrDraw() const;
  int move_count_ = 0;
  uint64_t nodes_total_ = 0;

 private:
  // Ends the game with a reset mobility score for the side to move.
  void SetRmobScore(int score);
  // Plays the moves of the reset mobility tablebases until the score of the
  // game is secured. Returns false if they don't have the position.
  bool PlayRmobTablebases(bool training, bool playthrough);

  // options_[0] is for white player, [1] for black.
  PlayerOptions options_[2];
  // Node tree for player1 and player2. If the tree is shared between players,
  // tree_[0] == tree_[1].
  std::shared_ptr<classic::NodeTree> tree_[2];
  std::string orig_fen_;
  int start_ply_;

  // Search that is currently in progress. Stored in members so that Abort()
  // can stop it.
  std::unique_ptr<classic::Search> search_;
  bool abort_ = false;
  GameResult game_result_ = GameResult::UNDECIDED;
  bool adjudicated_ = false;
  std::optional<int> rmob_score_;
  // Plies between the last move and the moment when the score is secured.
  int rmob_plies_after_end_ = 0;
  // Random moves which were blunders, with the best move and its ply.
  std::vector<V6TrainingDataArray::RmobBlunder> blunders_;
  struct BestMove {
    int ply;
    Move move;
  };
  std::vector<BestMove> fork_moves_;
  // Track minimum eval for each player so that GetWorstEvalForWinnerOrDraw()
  // can be calculated after end of game.
  float min_eval_[2] = {1.0f, 1.0f};
  // Track the maximum eval for white win, draw, black win for comparison to
  // actual outcome.
  float max_eval_[3] = {0.0f, 0.0f, 0.0f};
  const bool chess960_;
  std::mutex mutex_;

  // Training data to send.
  V6TrainingDataArray training_data_;

  std::unique_ptr<SyzygyTablebase> syzygy_tb_;
};

}  // namespace lczero
