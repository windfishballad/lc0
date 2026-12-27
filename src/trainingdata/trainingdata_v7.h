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

#include <cstdint>

#include "trainingdata/trainingdata_v6.h"
#include "utils/cppattributes.h"

namespace lczero {

#pragma pack(push, 1)

struct V7TrainingData : V6TrainingData {
  // D standard deviation (q_st is already defined in V6TrainingData).
  float d_st;
  uint16_t opp_played_idx;
  uint16_t next_played_idx;
  // With reset mobility, see rmob/accrual.h for the scores:
  //  0: accrual for the side to move, before its move
  //  1: score of the game for the side to move
  //  2: 1 if these fields are used, 0 otherwise
  //  3: 1 if the policy and the values come from the tablebases, 0 if they come
  //     from a search
  //  4: 1 if the score [1] is not reliable, as a random move spoiled the game
  //     later on. The result then is the value of the search before this move
  float reserved[8];
} PACKED_STRUCT;
static_assert(sizeof(V7TrainingData) == 8396, "Wrong struct size");

#pragma pack(pop)

}  // namespace lczero