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

#include "neural/shared_params.h"

#include "neural/register.h"

namespace lczero {
const OptionId SharedBackendParams::kPolicySoftmaxTemp{
    "policy-softmax-temp", "PolicyTemperature",
    "Policy softmax temperature. Higher values make priors of move candidates "
    "closer to each other, widening the search."};
const OptionId SharedBackendParams::kHistoryFill{
    "history-fill", "HistoryFill",
    "Neural network uses 7 previous board positions in addition to the current "
    "one. During the first moves of the game such historical positions don't "
    "exist, but they can be synthesized. This parameter defines when to "
    "synthesize them (always, never, or only at non-standard fen position)."};
const OptionId SharedBackendParams::kWeightsId{
    {.long_flag = "weights",
     .uci_option = "WeightsFile",
     .help_text =
         "Path from which to load network weights.\nSetting it to "
         "<autodiscover> makes it search in ./ and ./weights/ subdirectories "
         "for the latest (by file date) file which looks like weights.",
     .short_flag = 'w',
     .visibility = OptionId::kAlwaysVisible}};
const OptionId SharedBackendParams::kBackendId{{
    .long_flag = "backend",
    .uci_option = "Backend",
    .help_text = "Neural network computational backend to use.",
    .short_flag = 'b',
}};
const OptionId SharedBackendParams::kBackendOptionsId{
    "backend-opts", "BackendOptions",
    "Parameters of neural network backend. Exact parameters differ per "
    "backend.",
    'o'};
const OptionId SharedBackendParams::kNNCacheSizeId{
    "nncache", "NNCacheSize",
    "Number of positions to store in a memory cache. A large cache can speed "
    "up searching, but takes memory."};
const OptionId SharedBackendParams::kRmobWeightsId{
    "rmob-weights", "RmobWeightsFile",
    "Weights of a second network, trained for reset mobility. Its policy and "
    "its value are blended with those of the main network, when it plays for "
    "reset mobility. Empty: only the main network."};
const OptionId SharedBackendParams::kRmobBackendId{
    "rmob-backend", "RmobBackend",
    "Backend of the reset mobility network. Empty: the same as the main one."};
const OptionId SharedBackendParams::kRmobBackendOptionsId{
    "rmob-backend-opts", "RmobBackendOptions",
    "Parameters of the backend of the reset mobility network."};
const OptionId SharedBackendParams::kRmobPolicyWeightId{
    "rmob-policy-weight", "RmobPolicyWeight",
    "Share of the reset mobility network in the policy."};
const OptionId SharedBackendParams::kRmobPolicySoftmaxTemp{
    "rmob-policy-softmax-temp", "RmobPolicyTemperature",
    "Policy softmax temperature of the reset mobility network."};
const OptionId SharedBackendParams::kRmobValueWeightId{
    "rmob-value-weight", "RmobValueWeight",
    "Share of the value of the reset mobility network in the value."};
const OptionId SharedBackendParams::kRmobDrawWeightId{
    "rmob-draw-weight", "RmobDrawWeight",
    "The rest of the value is W - L of the main network, plus its D times what "
    "the reset mobility network expects from games without a mate, times this. "
    "0 counts all of them as plain draws."};

void SharedBackendParams::Populate(OptionsParser* options) {
  options->Add<FloatOption>(kPolicySoftmaxTemp, 0.1f, 10.0f) = 1.359f;
  std::vector<std::string> history_fill_opt{"no", "fen_only", "always"};
  options->Add<ChoiceOption>(kHistoryFill, history_fill_opt) = "fen_only";

#if defined(EMBED)
  options->Add<StringOption>(SharedBackendParams::kWeightsId) = kEmbed;
#else
  options->Add<StringOption>(SharedBackendParams::kWeightsId) = kAutoDiscover;
#endif
  const auto backends = BackendManager::Get()->GetBackendNames();
  options->Add<ChoiceOption>(SharedBackendParams::kBackendId, backends) =
      backends.empty() ? "<none>" : backends[0];
  options->Add<StringOption>(SharedBackendParams::kBackendOptionsId);
  options->Add<IntOption>(SharedBackendParams::kNNCacheSizeId, 0, 999999999) =
      2000000;
  options->Add<StringOption>(kRmobWeightsId);
  options->Add<StringOption>(kRmobBackendId);
  options->Add<StringOption>(kRmobBackendOptionsId);
  options->Add<FloatOption>(kRmobPolicyWeightId, 0.0f, 1.0f) = 0.25f;
  options->Add<FloatOption>(kRmobPolicySoftmaxTemp, 0.1f, 10.0f) = 1.359f;
  options->Add<FloatOption>(kRmobValueWeightId, 0.0f, 1.0f) = 0.25f;
  options->Add<FloatOption>(kRmobDrawWeightId, 0.0f, 2.0f) = 1.0f;
}

}  // namespace lczero
