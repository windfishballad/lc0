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

#include "trainingdata/trainingdata.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#include "trainingdata/trainingdata_v7.h"

namespace lczero {

namespace {
std::tuple<float, float> DriftCorrect(float q, float d) {
  // Training data doesn't have a high number of nodes, so there shouldn't be
  // too much drift. Highest known value not caused by backend bug was 1.5e-7.
  const float allowed_eps = 0.000001f;
  if (q > 1.0f) {
    if (q > 1.0f + allowed_eps) {
      CERR << "Unexpectedly large drift in q " << q;
    }
    q = 1.0f;
  }
  if (q < -1.0f) {
    if (q < -1.0f - allowed_eps) {
      CERR << "Unexpectedly large drift in q " << q;
    }
    q = -1.0f;
  }
  if (d > 1.0f) {
    if (d > 1.0f + allowed_eps) {
      CERR << "Unexpectedly large drift in d " << d;
    }
    d = 1.0f;
  }
  if (d < 0.0f) {
    if (d < 0.0f - allowed_eps) {
      CERR << "Unexpectedly large drift in d " << d;
    }
    d = 0.0f;
  }
  float w = (1.0f - d + q) / 2.0f;
  float l = w - q;
  // Assume q drift is rarer than d drift and apply all correction to d.
  if (w < 0.0f || l < 0.0f) {
    float drift = 2.0f * std::min(w, l);
    if (drift < -allowed_eps) {
      CERR << "Unexpectedly large drift correction for d based on q. " << drift;
    }
    d += drift;
    // Since q is in range -1 to 1 - this correction should never push d outside
    // of range, but precision could be lost in calculations so just in case.
    if (d < 0.0f) {
      d = 0.0f;
    }
  }
  return {q, d};
}
}  // namespace

void V6TrainingDataArray::Write(TrainingDataWriter* writer, GameResult result,
                                bool adjudicated) const {
  if (training_data_.empty()) return;
  // Base estimate off of best_m.  If needed external processing can use a
  // different approach.
  float m_estimate = training_data_.back().best_m + training_data_.size() - 1;
  for (auto chunk : training_data_) {
    bool black_to_move = chunk.side_to_move_or_enpassant;
    if (IsCanonicalFormat(static_cast<pblczero::NetworkFormat::InputFormat>(
            chunk.input_format))) {
      black_to_move = (chunk.invariance_info & (1u << 7)) != 0;
    }
    if (result == GameResult::WHITE_WON) {
      chunk.result_q = black_to_move ? -1 : 1;
      chunk.result_d = 0;
    } else if (result == GameResult::BLACK_WON) {
      chunk.result_q = black_to_move ? 1 : -1;
      chunk.result_d = 0;
    } else if (result == GameResult::DRAW) {
      chunk.result_q = 0;
      chunk.result_d = 1;
    } else {
      // The game is undecided, there is no result to store. The rescorer
      // assigns one.
      chunk.result_q = 0;
      chunk.result_d = 0;
    }
    if (adjudicated) {
      chunk.invariance_info |= 1u << 5;  // Game adjudicated.
    }
    if (adjudicated && result == GameResult::UNDECIDED) {
      chunk.invariance_info |= 1u << 4;  // Max game length exceeded.
    }
    chunk.plies_left = m_estimate;
    m_estimate -= 1.0f;
    writer->WriteChunk(chunk);
  }
}

V6TrainingData V6TrainingDataArray::MakeChunk(const PositionHistory& history,
                                              int* transform_out) const {
  V6TrainingData result = {};
  const auto& position = history.Last();

  // Set version.
  result.version = 6;
  result.input_format = input_format_;

  // Populate planes.
  int& transform = *transform_out;
  InputPlanes planes = EncodePositionForNN(
      input_format_, history, 8, fill_empty_history_[position.IsBlackToMove()],
      &transform);
  int plane_idx = 0;
  for (auto& plane : result.planes) {
    plane = ReverseBitsInBytes(planes[plane_idx++].mask);
  }

  // Set illegal moves to have -1 probability.
  std::fill(std::begin(result.probabilities), std::end(result.probabilities),
            -1);

  const auto& castlings = position.GetBoard().castlings();
  // Populate castlings.
  // For non-frc trained nets, just send 1 like we used to.
  uint8_t our_queen_side = 1;
  uint8_t our_king_side = 1;
  uint8_t their_queen_side = 1;
  uint8_t their_king_side = 1;
  // If frc trained, send the bit mask representing rook position.
  if (Is960CastlingFormat(input_format_)) {
    our_queen_side <<= castlings.our_queenside_rook.idx;
    our_king_side <<= castlings.our_kingside_rook.idx;
    their_queen_side <<= castlings.their_queenside_rook.idx;
    their_king_side <<= castlings.their_kingside_rook.idx;
  }

  result.castling_us_ooo = castlings.we_can_000() ? our_queen_side : 0;
  result.castling_us_oo = castlings.we_can_00() ? our_king_side : 0;
  result.castling_them_ooo = castlings.they_can_000() ? their_queen_side : 0;
  result.castling_them_oo = castlings.they_can_00() ? their_king_side : 0;

  // Other params.
  if (IsCanonicalFormat(input_format_)) {
    result.side_to_move_or_enpassant =
        position.GetBoard().en_passant().as_int() >> 56;
    if ((transform & FlipTransform) != 0) {
      result.side_to_move_or_enpassant =
          ReverseBitsInBytes(result.side_to_move_or_enpassant);
    }
    // Send transform in deprecated move count so rescorer can reverse it to
    // calculate the actual move list from the input data.
    result.invariance_info =
        transform | (position.IsBlackToMove() ? (1u << 7) : 0u);
  } else {
    result.side_to_move_or_enpassant = position.IsBlackToMove() ? 1 : 0;
    result.invariance_info = 0;
  }
  result.dummy = 0;
  // There is no 50-move rule with the reset mobility tablebases.
  result.rule50_count = std::min(position.GetRule50Ply(), 100);
  return result;
}

void V6TrainingDataArray::Add(
    const classic::Node* node, const PositionHistory& history,
    classic::Eval best_eval, classic::Eval played_eval, bool best_is_proven,
    Move best_move, Move played_move, std::span<Move> legal_moves,
    const std::optional<EvalResult>& nneval, float policy_softmax_temp) {
  const auto& position = history.Last();
  int transform;
  V6TrainingData result = MakeChunk(history, &transform);

  // Populate probabilities.
  auto total_n = node->GetChildrenVisits();
  // Prevent garbage/invalid training data from being uploaded to server.
  // It's possible to have N=0 when there is only one legal move in position
  // (due to smart pruning).
  if (total_n == 0 && node->GetNumEdges() != 1) {
    throw Exception("Search generated invalid data!");
  }
  // Set moves probabilities according to their relative amount of visits.
  // Compute Kullback-Leibler divergence in nats (between policy and visits).
  float kld_sum = 0;
  float total = 0.0;
  for (const auto& child : node->Edges()) {
    const Move move = child.GetMove();
    float fracv = total_n > 0 ? child.GetN() / static_cast<float>(total_n) : 1;
    if (nneval) {
      size_t move_idx =
          std::find(legal_moves.begin(), legal_moves.end(), move) -
          legal_moves.begin();
      // Undo any softmax temperature in the cached data.
      float P = std::pow(nneval->p[move_idx], policy_softmax_temp);
      if (fracv > 0) {
        kld_sum += fracv * std::log(fracv / P);
      }
      total += P;
    }
    result.probabilities[MoveToNNIndex(move, transform)] = fracv;
  }
  if (nneval) {
    // Add small epsilon for backward compatibility with earlier value of 0.
    auto epsilon = std::numeric_limits<float>::min();
    kld_sum = std::max(kld_sum + std::log(total), 0.0f) + epsilon;
  }
  result.policy_kld = kld_sum;

  if (best_is_proven) {
    result.invariance_info |= 1u << 3;  // Best node is proven best;
  }
  // Game result is undecided.
  result.result_q = 0;
  result.result_d = 1;

  classic::Eval orig_eval;
  if (nneval) {
    orig_eval.wl = nneval->q;
    orig_eval.d = nneval->d;
    orig_eval.ml = nneval->m;
  } else {
    orig_eval.wl = std::numeric_limits<float>::quiet_NaN();
    orig_eval.d = std::numeric_limits<float>::quiet_NaN();
    orig_eval.ml = std::numeric_limits<float>::quiet_NaN();
  }

  // Aggregate evaluation WL.
  result.root_q = -node->GetWL();
  result.best_q = best_eval.wl;
  result.played_q = played_eval.wl;
  result.orig_q = orig_eval.wl;

  // Draw probability of WDL head.
  result.root_d = node->GetD();
  result.best_d = best_eval.d;
  result.played_d = played_eval.d;
  result.orig_d = orig_eval.d;

  std::tie(result.best_q, result.best_d) =
      DriftCorrect(result.best_q, result.best_d);
  std::tie(result.root_q, result.root_d) =
      DriftCorrect(result.root_q, result.root_d);
  std::tie(result.played_q, result.played_d) =
      DriftCorrect(result.played_q, result.played_d);

  result.root_m = node->GetM();
  result.best_m = best_eval.ml;
  result.played_m = played_eval.ml;
  result.orig_m = orig_eval.ml;

  result.visits = node->GetN();
  if (position.IsBlackToMove()) {
    best_move.Flip();
    played_move.Flip();
  }
  result.best_idx = MoveToNNIndex(best_move, transform);
  result.played_idx = MoveToNNIndex(played_move, transform);
  result.q_st = 0.0f;

  // Unknown here - will be filled in once the full data has been collected.
  result.plies_left = 0;
  training_data_.push_back(result);
  if (rmob::IsActive()) rmob_info_.push_back({position.GetAccrual(), false});
}

void V6TrainingDataArray::AddSolved(
    const PositionHistory& history,
    std::span<const rmob::RankedMove> ranked_moves, Move played_move) {
  const auto& position = history.Last();
  int transform;
  V6TrainingData result = MakeChunk(history, &transform);

  // All the moves which are as good as the best one get the same probability.
  const rmob::RankedMove& best = ranked_moves.front();
  auto is_best = [&](const rmob::RankedMove& move) {
    return move.score == best.score && move.distance == best.distance;
  };
  const int best_count =
      std::count_if(ranked_moves.begin(), ranked_moves.end(), is_best);
  for (const auto& move : ranked_moves) {
    result.probabilities[MoveToNNIndex(move.move, transform)] =
        is_best(move) ? 1.0f / best_count : 0.0f;
  }
  result.best_idx = MoveToNNIndex(best.move, transform);
  result.played_idx = MoveToNNIndex(played_move, transform);
  result.invariance_info |= 1u << 3;  // Best node is proven best;
  result.visits = 1;

  const float wl =
      rmob::ScoreOutcome(best.score, position.IsBlackToMove()).wl;
  // The distance is in moves of the side which benefits from the outcome.
  const float m = 2 * best.distance - (best.score > 0 ? 1 : 0);
  result.root_q = result.best_q = result.played_q = wl;
  result.root_d = result.best_d = result.played_d = 1.0f - std::abs(wl);
  result.root_m = result.best_m = result.played_m = std::max(m, 0.0f);
  result.orig_q = result.orig_d = result.orig_m =
      std::numeric_limits<float>::quiet_NaN();
  result.policy_kld = std::numeric_limits<float>::min();

  training_data_.push_back(result);
  rmob_info_.push_back({position.GetAccrual(), true});
}

void V6TrainingDataArray::WriteRmob(
    TrainingDataWriter* writer, const RmobResult& result,
    std::span<const RmobBlunder> blunders) const {
  assert(rmob_info_.size() == training_data_.size());
  const int size = training_data_.size();
  std::vector<V7TrainingData> chunks(size);

  // Short term averages of the values in the rest of the game, the same as the
  // ones which the trainer computes for the V6 format.
  constexpr float kDecay = 5.0f / 6.0f;
  float q_st = 0.0f;
  float d_st = 0.0f;
  // The first blunder which was played from the current position on, if any.
  const RmobBlunder* blunder = nullptr;
  for (int i = size - 1; i >= 0; --i) {
    if (!blunders.empty() && blunders.back().index == i) {
      blunder = &blunders.back();
      blunders = blunders.first(blunders.size() - 1);
    }
    V7TrainingData& chunk = chunks[i];
    static_cast<V6TrainingData&>(chunk) = training_data_[i];
    chunk.version = 7;

    // The sides alternate.
    const float decay = i == size - 1 ? 0.0f : kDecay;
    q_st = -decay * q_st + (1.0f - decay) * chunk.root_q;
    d_st = decay * d_st + (1.0f - decay) * chunk.root_d;
    chunk.q_st = q_st;
    chunk.d_st = d_st;
    auto played_idx = [&](int idx) -> uint16_t {
      return idx < size ? training_data_[idx].played_idx : 65535;
    };
    chunk.opp_played_idx = played_idx(i + 1);
    chunk.next_played_idx = played_idx(i + 2);

    const bool black_to_move =
        IsCanonicalFormat(static_cast<pblczero::NetworkFormat::InputFormat>(
            chunk.input_format))
            ? (chunk.invariance_info & (1u << 7)) != 0
            : chunk.side_to_move_or_enpassant != 0;
    const RmobResult& end = blunder && blunder->fork ? *blunder->fork : result;
    const int score = black_to_move ? -end.white_score : end.white_score;
    if (blunder && !blunder->fork) {
      const V6TrainingData& last = training_data_[blunder->index];
      const int plies = blunder->index - i;
      chunk.result_q = plies % 2 ? -last.best_q : last.best_q;
      chunk.result_d = last.best_d;
      chunk.plies_left = plies + last.best_m;
      chunk.reserved[4] = 1.0f;
    } else {
      chunk.result_q = rmob::ScoreOutcome(score, black_to_move).wl;
      chunk.result_d = 1.0f - std::abs(chunk.result_q);
      chunk.plies_left =
          (blunder ? blunder->index + 1 : size) - i + end.plies_after_end;
    }
    if (end.adjudicated) {
      // Game adjudicated, max game length exceeded.
      chunk.invariance_info |= (1u << 5) | (1u << 4);
    }
    chunk.reserved[0] = rmob_info_[i].accrual;
    chunk.reserved[1] = score;
    chunk.reserved[2] = 1.0f;
    chunk.reserved[3] = rmob_info_[i].solved ? 1.0f : 0.0f;
  }
  for (const auto& chunk : chunks) writer->WriteChunk(chunk);
}

}  // namespace lczero
