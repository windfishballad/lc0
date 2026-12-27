/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2021 The LCZero Authors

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

#include "neural/backend.h"
#include "rmob/rmob.h"
#include "search/classic/node.h"
#include "trainingdata/writer.h"
#include "trainingdata/trainingdata_v6.h"

namespace lczero {

class V6TrainingDataArray {
 public:
  V6TrainingDataArray(FillEmptyHistory white_fill_empty_history,
                      FillEmptyHistory black_fill_empty_history,
                      pblczero::NetworkFormat::InputFormat input_format)
      : fill_empty_history_{white_fill_empty_history, black_fill_empty_history},
        input_format_(input_format) {}

  // Add a chunk.
  void Add(const classic::Node* node, const PositionHistory& history,
           classic::Eval best_eval, classic::Eval played_eval,
           bool best_is_proven, Move best_move, Move played_move,
           std::span<Move> legal_moves,
           const std::optional<EvalResult>& nneval, float policy_softmax_temp);

  // Adds a position with the ranked moves of the reset mobility tablebases.
  void AddSolved(const PositionHistory& history,
                 std::span<const rmob::RankedMove> ranked_moves,
                 Move played_move);

  // Writes training data to a file.
  void Write(TrainingDataWriter* writer, GameResult result,
             bool adjudicated) const;

  // How a game with reset mobility ended.
  struct RmobResult {
    // Score for White.
    int white_score = 0;
    // Plies from the last move until the score is secured.
    int plies_after_end = 0;
    bool adjudicated = false;
  };
  // A random move which was a blunder. The end of the game says nothing about
  // the positions until this one.
  struct RmobBlunder {
    // Number of the chunk of the position where it was played.
    int index;
    // End of the game with the best move instead, with the plies counted from
    // the position after it. If it was not played, the value of the search is
    // the result, and the score is unknown.
    std::optional<RmobResult> fork;
  };

  // The same with reset mobility, in the V7 format. The blunders are in the
  // order of the game.
  void WriteRmob(TrainingDataWriter* writer, const RmobResult& result,
                 std::span<const RmobBlunder> blunders = {}) const;

  int size() const { return training_data_.size(); }

 private:
  // What only depends on the position.
  V6TrainingData MakeChunk(const PositionHistory& history,
                           int* transform) const;

  struct RmobInfo {
    int accrual;
    bool solved;
  };

  std::vector<V6TrainingData> training_data_;
  // Only with reset mobility, one for each chunk.
  std::vector<RmobInfo> rmob_info_;
  FillEmptyHistory fill_empty_history_[2];
  pblczero::NetworkFormat::InputFormat input_format_;
};

}  // namespace lczero
