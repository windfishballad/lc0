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

#pragma once

#include <memory>
#include <span>

#include "neural/backend.h"
#include "rmob/accrual.h"
#include "utils/optionsdict.h"

// Two networks together: the main one, which knows normal chess, and one trained
// for reset mobility. The main network can be replaced by a better one without
// training anything: only the weights of the blend have to be tuned again.
//
// Policy: P = (1 - a) P_main + a P_rmob
// Value:  Q = (1 - b) (W - L + c D g) + b Q_rmob
// with W, D and L of the main network, and g the value the reset mobility network
// expects from the games which don't end by a mate. With a komi these games are
// won, equal or lost with the probabilities of their scores, and c is not used:
// Q = (1 - b) (W + D P(better) - L - D P(worse)) + b Q_rmob
namespace lczero {

struct BlendWeights {
  float policy;  // a
  float value;   // b
  float draw;    // c
};

// Blends @rmob, with what it says about the games @without_mate, into @main.
// Without moves only the value is.
void BlendResults(const BlendWeights& weights, const EvalResult& rmob,
                  const rmob::WithoutMate& without_mate, bool has_komi,
                  const EvalResultPtr& main);

// The main backend of the options together with the reset mobility one.
std::unique_ptr<Backend> CreateBlend(const OptionsDict& options);

// The backends always answer for reset mobility without a komi. With one, this
// replaces the value of a network with a score head by the results of its scores.
std::unique_ptr<Backend> AddKomi(std::unique_ptr<Backend> backend);

}  // namespace lczero
