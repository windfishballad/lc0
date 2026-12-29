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

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>
#include <utility>

#include "neural/register.h"
#include "neural/shared_params.h"
#include "rmob/rmob.h"
#include "utils/atomic_vector.h"
#include "utils/logging.h"
#include "utils/trace.h"

namespace lczero {

void BlendResults(const BlendWeights& weights, const EvalResult& rmob, float g,
                  const EvalResultPtr& main) {
  if (main.q && main.d) {
    // More than a win is not possible.
    const float draw = std::clamp(weights.draw * g, -1.0f, 1.0f);
    const float q = *main.q + *main.d * draw;
    const float d = *main.d * (1.0f - std::abs(draw));
    *main.q = std::lerp(q, rmob.q, weights.value);
    *main.d = std::lerp(d, rmob.d, weights.value);
  }
  assert(main.p.empty() || main.p.size() == rmob.p.size());
  for (size_t i = 0; i < main.p.size(); ++i) {
    main.p[i] = std::lerp(main.p[i], rmob.p[i], weights.policy);
  }
}

namespace {

class Blend : public Backend {
 public:
  explicit Blend(const OptionsDict& options)
      : main_backend_(
            options.Get<std::string>(SharedBackendParams::kBackendId)),
        rmob_backend_(RmobBackendName(options)) {
    main_ = BackendManager::Get()->CreateFromName(main_backend_, options);
    OptionsDict rmob_options(&options);
    SetRmobOptions(&rmob_options);
    rmob_ = BackendManager::Get()->CreateFromName(rmob_backend_, rmob_options);
    attributes_ = main_->GetAttributes();
    const BackendAttributes rmob = rmob_->GetAttributes();
    if (!attributes_.has_wdl || !rmob.has_wdl) {
      throw Exception("The networks of a blend need a WDL output.");
    }
    if (!rmob.has_accrual_input) {
      CERR << "The reset mobility network has no score head: "
              "RmobDrawWeight has no effect.";
    }
    attributes_.has_accrual_input |= rmob.has_accrual_input;
    attributes_.runs_on_cpu &= rmob.runs_on_cpu;
    attributes_.maximum_batch_size =
        std::min(attributes_.maximum_batch_size, rmob.maximum_batch_size);
    attributes_.recommended_batch_size = std::min(
        attributes_.recommended_batch_size, attributes_.maximum_batch_size);
    Configure(options);
  }

  BackendAttributes GetAttributes() const override { return attributes_; }
  std::unique_ptr<BackendComputation> CreateComputation() override;

  UpdateConfigurationResult UpdateConfiguration(
      const OptionsDict& options) override {
    OptionsDict rmob_options(&options);
    SetRmobOptions(&rmob_options);
    if (main_backend_ !=
            options.Get<std::string>(SharedBackendParams::kBackendId) ||
        rmob_backend_ != RmobBackendName(options) ||
        main_->UpdateConfiguration(options) == NEED_RESTART ||
        rmob_->UpdateConfiguration(rmob_options) == NEED_RESTART) {
      return NEED_RESTART;
    }
    Configure(options);
    return UPDATE_OK;
  }

 private:
  static std::string RmobBackendName(const OptionsDict& options) {
    const auto name =
        options.Get<std::string>(SharedBackendParams::kRmobBackendId);
    return name.empty()
               ? options.Get<std::string>(SharedBackendParams::kBackendId)
               : name;
  }

  // The options of the main network replaced by those of the other one.
  static void SetRmobOptions(OptionsDict* options) {
    options->Set<std::string>(SharedBackendParams::kBackendId,
                              RmobBackendName(*options));
    options->Set<std::string>(
        SharedBackendParams::kBackendOptionsId,
        options->Get<std::string>(SharedBackendParams::kRmobBackendOptionsId));
    options->Set<std::string>(
        SharedBackendParams::kWeightsId,
        options->Get<std::string>(SharedBackendParams::kRmobWeightsId));
    options->Set<float>(
        SharedBackendParams::kPolicySoftmaxTemp,
        options->Get<float>(SharedBackendParams::kRmobPolicySoftmaxTemp));
  }

  void Configure(const OptionsDict& options) {
    Backend::UpdateConfiguration(options);
    weights_ = {
        options.Get<float>(SharedBackendParams::kRmobPolicyWeightId),
        options.Get<float>(SharedBackendParams::kRmobValueWeightId),
        options.Get<float>(SharedBackendParams::kRmobDrawWeightId)};
  }

  const std::string main_backend_;
  const std::string rmob_backend_;
  std::unique_ptr<Backend> main_;
  std::unique_ptr<Backend> rmob_;
  BackendAttributes attributes_;
  BlendWeights weights_;

  friend class BlendComputation;
};

class BlendComputation : public BackendComputation {
 public:
  explicit BlendComputation(Blend* blend)
      : blend_(blend),
        // Normal chess is for the main network alone.
        use_rmob_(rmob::IsActive()),
        main_(blend->main_->CreateComputation()),
        rmob_(use_rmob_ ? blend->rmob_->CreateComputation() : nullptr),
        entries_(blend->attributes_.maximum_batch_size) {}

  size_t UsedBatchSize() const override { return entries_.size(); }

  // The search may do this from several threads.
  AddInputResult AddInput(const EvalPosition& pos,
                          EvalResultPtr result) override {
    Entry& entry = entries_[entries_.emplace_back()];
    if (!use_rmob_) {
      main_->AddInput(pos, result);
      return ENQUEUED_FOR_EVAL;
    }
    // The value is blended even when the caller wants only a part of it.
    entry.result = result;
    if (!result.q) entry.result.q = &entry.q;
    if (!result.d) entry.result.d = &entry.d;
    entry.rmob.p.resize(result.p.size());
    main_->AddInput(pos, entry.result);
    EvalResultPtr rmob = entry.rmob.AsPtr();
    rmob.g = &entry.g;
    rmob_->AddInput(pos, rmob);
    return ENQUEUED_FOR_EVAL;
  }

  void ComputeBlocking(ComputationCallback callback) override {
    LCTRACE_FUNCTION_SCOPE;
    if (entries_.size() != 0) {
      if (use_rmob_) rmob_->ComputeBlocking();
      main_->ComputeBlocking();
    }
    // Once, when both are done.
    callback(ComputationEvent::FIRST_BACKEND_IDLE);
    if (!use_rmob_) return;
    for (Entry& entry : entries_) {
      BlendResults(blend_->weights_, entry.rmob, entry.g, entry.result);
    }
  }

 private:
  struct Entry {
    EvalResultPtr result;
    EvalResult rmob = {};
    float g = 0.0f;
    float q;
    float d;
  };

  Blend* blend_;
  const bool use_rmob_;
  std::unique_ptr<BackendComputation> main_;
  std::unique_ptr<BackendComputation> rmob_;
  AtomicVector<Entry> entries_;
};

std::unique_ptr<BackendComputation> Blend::CreateComputation() {
  return std::make_unique<BlendComputation>(this);
}

}  // namespace

std::unique_ptr<Backend> CreateBlend(const OptionsDict& options) {
  return std::make_unique<Blend>(options);
}

}  // namespace lczero
