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

#include "engine.h"

#include <algorithm>
#include <cmath>

#include "chess/position.h"
#include "neural/backend.h"
#include "neural/memcache.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "rmob/rmob.h"
#include "syzygy/syzygy.h"

namespace lczero {
namespace {
const OptionId kSyzygyTablebaseId{
    {.long_flag = "syzygy-paths",
     .uci_option = "SyzygyPath",
     .help_text =
         "List of Syzygy tablebase directories, list entries separated by "
         "system separator (\";\" for Windows, \":\" for Linux).",
     .short_flag = 's',
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kRmobTablebaseId{
    {.long_flag = "rmob-paths",
     .uci_option = "RmobPath",
     .help_text =
         "List of reset mobility tablebase directories, list entries separated "
         "by \":\". They are used if the go command has \"rmob\" or \"komi\": the "
         "engine then plays for reset mobility, and draws are worth more or "
         "less depending on the number of legal moves that the sides have left "
         "to each other since the last capture or pawn move.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kRmobProbeLimitId{
    {.long_flag = "rmob-probe-limit",
     .uci_option = "RmobProbeLimit",
     .help_text = "Largest number of pieces of the positions for which reset "
                  "mobility tablebases are used. There is no 50-move rule in "
                  "these positions. 0: play without the tablebases.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kStrictUciTiming{
    {.long_flag = "strict-uci-timing",
     .uci_option = "StrictTiming",
     .help_text = "The UCI host compensates for lag, waits for the 'readyok' "
                  "reply before sending 'go' and only then starts timing.",
     .visibility = OptionId::kProOnly}};
const OptionId kPonderId{
    {.long_flag = "",
     .uci_option = "Ponder",
     .help_text =
         "Indicates to the engine that it will be requested to ponder. Not "
         "currently used.",
     .visibility = OptionId::kAlwaysVisible}};

const OptionId kPreload{"preload", "",
                        "Initialize backend and load net on engine startup."};
}  // namespace

void Engine::PopulateOptions(OptionsParser* options) {
  options->Add<BoolOption>(kPonderId) = false;
  options->Add<StringOption>(kSyzygyTablebaseId);
  options->Add<StringOption>(kRmobTablebaseId);
  options->Add<IntOption>(kRmobProbeLimitId, 0, 6) = 6;
  options->Add<BoolOption>(kStrictUciTiming) = false;
  options->Add<BoolOption>(kPreload) = false;
}

namespace {
GameState MakeGameState(const std::string& fen,
                        const std::vector<std::string>& moves) {
  GameState state;
  state.startpos = Position::FromFen(fen);
  ChessBoard cur_board = state.startpos.GetBoard();
  state.moves.reserve(moves.size());
  for (const auto& move : moves) {
    Move m = cur_board.ParseMove(move);
    state.moves.push_back(m);
    cur_board.ApplyMove(m);
    cur_board.Mirror();
  }
  return state;
}
}  // namespace

class Engine::UciPonderForwarder : public UciResponder {
 public:
  UciPonderForwarder(Engine* engine) : engine_(engine) {}

  void OutputBestMove(BestMoveInfo* info) override {
    if (!wrapped_) return;
    wrapped_->OutputBestMove(info);
  }
  void OutputThinkingInfo(std::vector<ThinkingInfo>* infos) override {
    if (!wrapped_) return;
    assert(!engine_->last_go_params_ || engine_->last_position_);
    if (engine_->last_go_params_ && engine_->last_go_params_->ponder &&
        !engine_->last_position_->moves.empty()) {
      const Move ponder_move_ = engine_->last_position_->moves.back();
      // Output all stats from main variation (not necessary the ponder move)
      // but PV only from ponder move.
      ThinkingInfo ponder_info;
      for (const auto& info : *infos) {
        if (info.multipv <= 1) {
          ponder_info = info;
          if (ponder_info.mate) ponder_info.mate = -*ponder_info.mate;
          if (ponder_info.score) ponder_info.score = -*ponder_info.score;
          if (ponder_info.depth > 1) ponder_info.depth--;
          if (ponder_info.seldepth > 1) ponder_info.seldepth--;
          if (ponder_info.wdl)
            std::swap(ponder_info.wdl->w, ponder_info.wdl->l);
          ponder_info.pv.clear();
        }
        if (!info.pv.empty() && info.pv[0] == ponder_move_) {
          ponder_info.pv.assign(info.pv.begin() + 1, info.pv.end());
        }
      }
      infos->clear();
      infos->push_back(ponder_info);
    }
    wrapped_->OutputThinkingInfo(infos);
  }

  void Register(UciResponder* wrapped) {
    if (wrapped_) {
      throw Exception("UciPonderForwarder already has a wrapped responder");
    }
    wrapped_ = wrapped;
  }
  void Unregister(UciResponder* wrapped) {
    if (wrapped_ != wrapped) {
      throw Exception("UciPonderForwarder doesn't have this wrapped responder");
    }
    wrapped_ = nullptr;
  }

 private:
  UciResponder* wrapped_ = nullptr;
  Engine* const engine_;
};

Engine::Engine(const SearchFactory& factory, const OptionsDict& opts)
    : uci_forwarder_(std::make_unique<UciPonderForwarder>(this)),
      options_(opts),
      search_(factory.CreateSearch(uci_forwarder_.get(), &options_)) {
  if (options_.Get<bool>(kPreload)) {
    UpdateBackendConfig();
    EnsureSyzygyTablebasesLoaded();
    EnsureRmobTablebasesLoaded();
  }
}

Engine::~Engine() { EnsureSearchStopped(); }

void Engine::EnsureSearchStopped() {
  {
    std::lock_guard<std::mutex> lock(solved_mutex_);
    solved_bestmove_.reset();
  }
  solved_cv_.notify_all();
  search_->AbortSearch();
  search_->WaitSearch();
}

void Engine::UpdateBackendConfig() {
  LOGFILE << "Update backend configuration.";
  const std::string backend_name =
      options_.Get<std::string>(SharedBackendParams::kBackendId);
  if (!backend_ || backend_name != backend_name_ ||
      backend_->UpdateConfiguration(options_) == Backend::NEED_RESTART) {
    backend_name_ = backend_name;
    backend_ = CreateMemCache(BackendManager::Get()->CreateFromParams(options_),
                              options_, search_->GetMaxOutOfOrderFactor(),
                              search_->GetConcurrentThreadCount());
    search_->SetBackend(backend_.get());
  } else {
    backend_->SetCacheSize(
        options_.Get<int>(SharedBackendParams::kNNCacheSizeId),
        search_->GetConcurrentThreadCount());
  }
}

void Engine::EnsureSyzygyTablebasesLoaded() {
  const std::string tb_paths = options_.Get<std::string>(kSyzygyTablebaseId);
  if (tb_paths == previous_tb_paths_) return;
  previous_tb_paths_ = tb_paths;

  if (tb_paths.empty()) {
    LOGFILE << "Reset Syzygy tablebases.";
    syzygy_tb_.reset();
  } else {
    syzygy_tb_ = std::make_unique<SyzygyTablebase>();
    CERR << "Loading Syzygy tablebases from " << tb_paths;
    if (!syzygy_tb_->init(tb_paths)) {
      CERR << "Failed to load Syzygy tablebases!";
      syzygy_tb_.reset();
    }
  }

  search_->SetSyzygyTablebase(syzygy_tb_.get());
}

void Engine::EnsureRmobTablebasesLoaded() {
  const std::string paths = options_.Get<std::string>(kRmobTablebaseId);
  if (paths == previous_rmob_paths_) return;
  previous_rmob_paths_ = paths;

  if (paths.empty()) {
    LOGFILE << "Reset the reset mobility tablebases.";
  } else {
    CERR << "Loading reset mobility tablebases from " << paths;
  }
  const int pieces = rmob::LoadTablebases(paths);
  if (pieces > 0) {
    CERR << "Found reset mobility tablebases up to " << pieces << " pieces.";
  } else if (!paths.empty()) {
    CERR << "Failed to load reset mobility tablebases!";
  }
}

void Engine::ConfigureRmob(const GoParams& params) {
  // The settings are used by the search, so it can't be running.
  if (params.rmob || rmob::IsActive()) EnsureSearchStopped();
  if (rmob::Configure(params.rmob, options_.Get<int>(kRmobProbeLimitId),
                      params.komi)) {
    // `ucinewgame` announced another game, or didn't say which one. The values in
    // the tree were for other rules.
    search_->NewGame();
    // So were those of the networks with a score head.
    if (backend_) backend_->ClearCache();
  }
}

// Initializes the search with either the specified position for the normal
// search or the position one ply trimmed for the ponder search.
void Engine::InitializeSearchPosition(bool for_ponder) {
  LOGFILE << "Setting a new search position.";
  assert(last_position_);
  if (!for_ponder || last_position_->moves.empty()) {
    search_->SetPosition(*last_position_);
    return;
  }
  GameState position = *last_position_;
  position.moves.pop_back();
  search_->SetPosition(position);
  return;
}

void Engine::SetPosition(const std::string& fen,
                         const std::vector<std::string>& moves) {
  EnsureSearchStopped();
  strict_uci_timing_ = options_.Get<bool>(kStrictUciTiming);
  isready_seen_ = false;
  search_->StartClock();
  UpdateBackendConfig();
  EnsureSyzygyTablebasesLoaded();
  EnsureRmobTablebasesLoaded();
  last_position_ = MakeGameState(fen, moves);
}

void Engine::NewGame(const NewGameParams& params) {
  EnsureSearchStopped();
  // Everything depends on what the game is played for. The tablebases come first
  // as their number of pieces is one of the settings.
  EnsureRmobTablebasesLoaded();
  rmob::Configure(params.rmob, options_.Get<int>(kRmobProbeLimitId),
                  params.komi);
  if (backend_) backend_->ClearCache();
  search_->NewGame();
  SetPosition(ChessBoard::kStartposFen, {});
}

void Engine::Go(const GoParams& params) {
  ConfigureRmob(params);
  if ((strict_uci_timing_ && isready_seen_) ||
      !(params.wtime || params.btime)) {
    search_->StartClock();
  }
  if (!last_position_) NewGame({.rmob = params.rmob, .komi = params.komi});
  last_go_params_ = params;
  StartSearch();
}

void Engine::StartSearch() {
  // The position may have been set with other settings.
  last_position_->startpos.ResetAccrual();
  solved_ = RespondFromRmobTablebases();
  if (solved_) return;
  InitializeSearchPosition(last_go_params_->ponder);
  search_->StartSearch(*last_go_params_);
}

bool Engine::RespondFromRmobTablebases() {
  if (!rmob::IsActive()) return false;
  const GoParams& params = *last_go_params_;
  PositionHistory history;
  history.Reset(last_position_->startpos);
  for (const Move move : last_position_->moves) history.Append(move);
  const Position& pos = history.Last();
  const bool black = pos.IsBlackToMove();

  MoveList searchmoves;
  const MoveList legal_moves = pos.GetBoard().GenerateLegalMoves();
  for (const std::string& text : params.searchmoves) {
    const Move move = pos.GetBoard().ParseMove(text);
    if (std::find(legal_moves.begin(), legal_moves.end(), move) !=
        legal_moves.end()) {
      searchmoves.push_back(move);
    }
  }
  if (searchmoves.empty() && !params.searchmoves.empty()) return false;
  const auto ranked = rmob::RankRootMoves(history, searchmoves);
  if (ranked.empty()) return false;

  const rmob::RankedMove& best = ranked.front();
  Move bestmove = best.move;
  if (black) bestmove.Flip();
  // While pondering the output is about the position before the ponder move.
  if (!params.ponder) {
    const rmob::Outcome outcome = rmob::ScoreOutcome(best.score, black);
    ThinkingInfo info{
        .depth = 1,
        .seldepth = 1,
        .nodes = static_cast<int64_t>(ranked.size()),
        .wdl =
            ThinkingInfo::WDL{
                .w = static_cast<int>(std::max(outcome.wl, 0.0f) * 1000),
                .d = static_cast<int>((1.0f - std::abs(outcome.wl)) * 1000),
                .l = static_cast<int>(std::max(-outcome.wl, 0.0f) * 1000)},
        .tb_hits = 0,
        .rmob_tb_hits = static_cast<int>(ranked.size()),
        .pv = {bestmove},
        .comment = "rmob " + rmob::ScoreToString(best.score)};
    if (std::abs(best.score) == rmob::kScoreMate) {
      const int distance = std::max(best.distance, 1);
      info.mate = best.score > 0 ? distance : -distance;
    } else {
      // Centipawns as in the search.
      info.score = static_cast<int>(45 * std::tan(1.56728071628 * outcome.wl));
    }
    info.comment +=
        " in " + std::to_string(best.distance) + " accrual " + rmob::ScoreToString(rmob::FullAccrual(history));
    if (rmob::Komi() != 0) {
      info.comment += outcome.result == GameResult::WHITE_WON   ? " komi win"
                      : outcome.result == GameResult::BLACK_WON ? " komi loss"
                                                                : " komi draw";
    }
    std::vector<ThinkingInfo> infos = {info};
    uci_forwarder_->OutputThinkingInfo(&infos);
  }

  BestMoveInfo bestmove_info(bestmove);
  if (params.infinite || params.ponder) {
    // Only after a stop.
    std::lock_guard<std::mutex> lock(solved_mutex_);
    solved_bestmove_ = bestmove_info;
  } else {
    uci_forwarder_->OutputBestMove(&bestmove_info);
  }
  return true;
}

void Engine::EnsureReady() { isready_seen_ = true; }

void Engine::Wait() {
  if (!solved_) {
    search_->WaitSearch();
    return;
  }
  std::unique_lock<std::mutex> lock(solved_mutex_);
  solved_cv_.wait(lock, [&] { return !solved_bestmove_; });
}

void Engine::Stop() {
  if (!solved_) {
    search_->StopSearch();
    return;
  }
  std::optional<BestMoveInfo> bestmove;
  {
    std::lock_guard<std::mutex> lock(solved_mutex_);
    bestmove.swap(solved_bestmove_);
  }
  if (bestmove) uci_forwarder_->OutputBestMove(&*bestmove);
  solved_cv_.notify_all();
}

void Engine::PonderHit() {
  if (!last_go_params_ || !last_go_params_->ponder) return;
  EnsureSearchStopped();
  search_->StartClock();
  last_go_params_->ponder = false;
  StartSearch();
}

void Engine::RegisterUciResponder(UciResponder* responder) {
  uci_forwarder_->Register(responder);
}

void Engine::UnregisterUciResponder(UciResponder* responder) {
  uci_forwarder_->Unregister(responder);
}

}  // namespace lczero
