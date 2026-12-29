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

#include "tools/teach.h"

#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "chess/position.h"
#include "neural/backend.h"
#include "neural/decoder.h"
#include "neural/encoder.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "trainingdata/reader.h"
#include "trainingdata/trainingdata_v7.h"
#include "trainingdata/writer.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace {

const OptionId kInputId{"input", "", "Directory with the V7 training games."};
const OptionId kOutputId{
    "output", "",
    "Where to write the games, as a list of WEIGHT:DIRECTORY separated by "
    "commas. The weight is the part of the policy which comes from the "
    "network, the rest comes from the visits of the search. With \"both\" as "
    "the weight, each value has the two of them, see PackPolicies()."};
const OptionId kTeachThreadsId{"teach-threads", "", "Number of threads."};
const OptionId kFilesId{"files", "", "Maximum number of games, 0 for all."};

// Both policies in one float, for a training which blends the network's policy
// with the one which learns: V * 4096 + P, V = 4095 v of the visits, and
// P = 4095 sqrt(p) of the network. Exact, as it's below 2^24. Moves which are
// not legal stay at -1.
float PackPolicies(float visits, float network) {
  auto quantize = [](float x) {
    return std::round(4095.0f * std::clamp(x, 0.0f, 1.0f));
  };
  return quantize(visits) * 4096.0f + quantize(std::sqrt(network));
}

struct Output {
  bool both;
  float weight;
  std::filesystem::path directory;
};

std::vector<Output> ParseOutputs(const std::string& text) {
  std::vector<Output> result;
  for (size_t start = 0; start < text.size();) {
    const size_t end = std::min(text.find(',', start), text.size());
    const std::string item = text.substr(start, end - start);
    const size_t colon = item.find(':');
    if (colon == std::string::npos) throw Exception("Bad output: " + item);
    const std::string weight = item.substr(0, colon);
    const bool both = weight == "both";
    result.push_back(
        {both, both ? 0.0f : std::stof(weight), item.substr(colon + 1)});
    std::filesystem::create_directories(result.back().directory);
    start = end + 1;
  }
  if (result.empty()) throw Exception("No --output.");
  return result;
}

std::vector<V7TrainingData> ReadGame(const std::string& filename) {
  gzFile file = gzopen(filename.c_str(), "rb");
  if (!file) throw Exception("Cannot open " + filename);
  std::vector<V7TrainingData> frames;
  V7TrainingData frame;
  int size;
  while ((size = gzread(file, &frame, sizeof(frame))) == sizeof(frame)) {
    if (frame.version != 7) throw Exception("Not V7: " + filename);
    frames.push_back(frame);
  }
  gzclose(file);
  if (size != 0) throw Exception("Truncated: " + filename);
  return frames;
}

// A position to evaluate, with what is needed to write the result back.
struct Item {
  V7TrainingData* frame;
  std::vector<Position> positions;
  MoveList moves;
  std::vector<int> indices;
  std::vector<float> policy;
};

struct Totals {
  std::mutex mutex;
  size_t games = 0, positions = 0, solved = 0, restarts = 0, same_best = 0;
  double visits_entropy = 0, teacher_entropy = 0, unvisited = 0;
};

bool SameMoves(const V7TrainingData& frame, const std::vector<int>& indices) {
  size_t legal = 0;
  for (float p : frame.probabilities) legal += p >= 0.0f;
  return legal == indices.size() &&
         std::all_of(indices.begin(), indices.end(),
                     [&](int i) { return frame.probabilities[i] >= 0.0f; });
}

// Replays the game to give the network its usual history. Where the moves don't
// lead to the next position, starts again from what the frame itself contains.
void AddGame(std::vector<V7TrainingData>& frames, std::vector<Item>* items,
             size_t* solved, size_t* restarts) {
  PositionHistory history;
  Move move;
  bool known = false;
  for (V7TrainingData& frame : frames) {
    const auto format =
        static_cast<pblczero::NetworkFormat::InputFormat>(frame.input_format);
    const int transform = IsCanonicalFormat(format) ? frame.invariance_info & 7 : 0;
    MoveList moves;
    std::vector<int> indices;
    auto generate = [&] {
      moves = history.Last().GetBoard().GenerateLegalMoves();
      indices.clear();
      for (Move m : moves) indices.push_back(MoveToNNIndex(m, transform));
      return SameMoves(frame, indices);
    };
    if (known) history.Append(move);
    if (!known || !generate()) {
      ChessBoard board;
      int rule50, gameply;
      PopulateBoard(format, PlanesFromTrainingData(frame), &board, &rule50,
                    &gameply);
      history.Reset(board, rule50, gameply);
      if (known) ++*restarts;
      if (!generate()) throw Exception("The legal moves of a frame are wrong.");
    }
    const auto played =
        std::find(indices.begin(), indices.end(), frame.played_idx);
    known = played != indices.end();
    if (known) move = moves[played - indices.begin()];
    if (frame.reserved[3] != 0.0f) {
      // The policy of the tablebases is exact.
      ++*solved;
      continue;
    }
    const auto all = history.GetPositions();
    items->push_back({&frame,
                      {all.end() - std::min<size_t>(all.size(), 8), all.end()},
                      std::move(moves),
                      std::move(indices),
                      {}});
    items->back().policy.resize(items->back().moves.size());
  }
}

double Entropy(const std::vector<float>& p) {
  double result = 0.0;
  for (float x : p) result -= x > 0.0f ? x * std::log(x) : 0.0f;
  return result;
}

void Work(const std::vector<std::filesystem::path>& files,
          const std::vector<Output>& outputs, Backend* backend,
          std::atomic<size_t>* next, Totals* totals) {
  constexpr size_t kGames = 16;
  const size_t batch = backend->GetAttributes().maximum_batch_size;
  while (true) {
    const size_t first = next->fetch_add(kGames);
    if (first >= files.size()) return;
    const size_t last = std::min(first + kGames, files.size());
    std::vector<std::vector<V7TrainingData>> games;
    std::vector<Item> items;
    size_t solved = 0, restarts = 0;
    for (size_t i = first; i < last; ++i) games.push_back(ReadGame(files[i]));
    for (auto& game : games) AddGame(game, &items, &solved, &restarts);
    for (size_t start = 0; start < items.size(); start += batch) {
      auto computation = backend->CreateComputation();
      const size_t end = std::min(start + batch, items.size());
      for (size_t i = start; i < end; ++i) {
        computation->AddInput({items[i].positions, items[i].moves},
                              EvalResultPtr{.p = items[i].policy});
      }
      computation->ComputeBlocking();
    }

    double visits_entropy = 0, teacher_entropy = 0, unvisited = 0;
    size_t same_best = 0;
    std::vector<std::vector<float>> visits;
    for (const Item& item : items) {
      std::vector<float>& v = visits.emplace_back();
      for (size_t i = 0; i < item.indices.size(); ++i) {
        v.push_back(item.frame->probabilities[item.indices[i]]);
        if (v.back() == 0.0f) unvisited += item.policy[i];
      }
      visits_entropy += Entropy(v);
      teacher_entropy += Entropy(item.policy);
      same_best += std::max_element(v.begin(), v.end()) - v.begin() ==
                   std::max_element(item.policy.begin(), item.policy.end()) -
                       item.policy.begin();
    }
    for (const Output& output : outputs) {
      for (size_t n = 0; n < items.size(); ++n) {
        const Item& item = items[n];
        for (size_t i = 0; i < item.indices.size(); ++i) {
          item.frame->probabilities[item.indices[i]] =
              output.both
                  ? PackPolicies(visits[n][i], item.policy[i])
                  : std::lerp(visits[n][i], item.policy[i], output.weight);
        }
      }
      // The policy of the tablebases, for both.
      std::vector<std::pair<float*, float>> exact;
      if (output.both) {
        for (auto& game : games) {
          for (V7TrainingData& frame : game) {
            if (frame.reserved[3] == 0.0f) continue;
            for (float& p : frame.probabilities) {
              if (p < 0.0f) continue;
              exact.emplace_back(&p, p);
              p = PackPolicies(p, p);
            }
          }
        }
      }
      for (size_t i = first; i < last; ++i) {
        // The final name appears only when the file is complete.
        const auto path = output.directory / files[i].filename();
        const std::string partial = path.string() + ".tmp";
        {
          TrainingDataWriter writer(partial);
          for (const auto& frame : games[i - first]) writer.WriteChunk(frame);
        }
        std::filesystem::rename(partial, path);
      }
      for (const auto& [p, value] : exact) *p = value;
    }
    std::lock_guard lock(totals->mutex);
    totals->games += last - first;
    totals->positions += items.size();
    totals->solved += solved;
    totals->restarts += restarts;
    totals->same_best += same_best;
    totals->visits_entropy += visits_entropy;
    totals->teacher_entropy += teacher_entropy;
    totals->unvisited += unvisited;
  }
}

}  // namespace

void Teach() {
  OptionsParser options;
  SharedBackendParams::Populate(&options);
  options.Add<StringOption>(kInputId) = "";
  options.Add<StringOption>(kOutputId) = "";
  options.Add<IntOption>(kTeachThreadsId, 1, 256) = 16;
  options.Add<IntOption>(kFilesId, 0, 100000000) = 0;
  if (!options.ProcessAllFlags()) return;
  const OptionsDict& dict = options.GetOptionsDict();

  const auto outputs = ParseOutputs(dict.Get<std::string>(kOutputId));
  std::vector<std::filesystem::path> files;
  for (const auto& entry :
       std::filesystem::directory_iterator(dict.Get<std::string>(kInputId))) {
    if (entry.path().extension() == ".gz") files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  if (const size_t n = dict.Get<int>(kFilesId); n && n < files.size()) {
    files.resize(n);
  }

  auto backend = BackendManager::Get()->CreateFromParams(dict);
  Totals totals;
  std::atomic<size_t> next = 0;
  std::vector<std::thread> threads;
  for (int i = 0; i < dict.Get<int>(kTeachThreadsId); ++i) {
    threads.emplace_back([&] {
      // As in main(), an error stops the program.
      Work(files, outputs, backend.get(), &next, &totals);
    });
  }
  for (auto& thread : threads) thread.join();
  const double n = std::max<size_t>(totals.positions, 1);
  std::cout << totals.games << " games, " << totals.positions
            << " positions taught, " << totals.solved
            << " kept from the tablebases, " << totals.restarts
            << " history restarts\n"
            << "same best move as the search: " << 100 * totals.same_best / n
            << "%\nentropy: visits " << totals.visits_entropy / n
            << ", network " << totals.teacher_entropy / n
            << "\npolicy of the network on moves without a visit: "
            << 100 * totals.unvisited / n << "%" << std::endl;
}

}  // namespace lczero
