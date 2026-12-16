/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file src/sym/z3_prover.cc
 * \brief Optional Z3 SMT solver backend for sym::Analyzer.
 *
 * The real implementation is compiled only when TVM_USE_Z3 is defined (set by
 * the USE_Z3 CMake option). Otherwise a conservative stub is compiled so the
 * C++ and Python APIs stay available without a Z3 dependency.
 */
#ifdef TVM_USE_Z3

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "constraint_helpers.h"
#include "tvm/ffi/cast.h"
#include "tvm/ffi/dtype.h"
#include "tvm/ffi/object.h"
#include "tvm/ffi/string.h"
#include "tvm/ir/expr.h"
#include "z3++.h"

namespace tvm::sym {
using namespace tvm::prim;

using namespace ffi;

namespace {

z3::expr IntegerValue(z3::context& ctx, const ffi::BigInt& value) {
  if (auto small = value.as<int64_t>(); small.has_value()) return ctx.int_val(*small);
  std::ostringstream os;
  os << value;
  return ctx.int_val(os.str().c_str());
}

struct Namespace {
  std::unordered_set<std::string> used_names;
  /// @brief Get a new name that is not used before
  /// This function is used to generate z3 variable names
  ///
  /// Z3 may deduplicate variables with the same name, which
  /// causes issues when different TVM variables are mapped to
  /// the same z3 variable.
  ///
  /// This function generates unique names by appending
  /// suffixes to the original expression string representation.
  ///
  /// such as : "x", "x$1", "x$2", ...
  std::string GetNewName(const PrimExpr& expr) {
    std::stringstream ss;
    ss << expr;
    auto name = ss.str();
    if (used_names.count(name) == 0) {
      used_names.insert(name);
      return name;
    }
    int idx = 1;
    std::string check_name = name + "$" + std::to_string(idx);
    while (used_names.count(check_name)) {
      idx++;
      check_name = name + "$" + std::to_string(idx);
    }
    used_names.insert(check_name);
    return check_name;
  }
};

}  // namespace

class Z3Prover::Impl final : tvm::ExprFunctor<z3::expr(const Expr&)> {
 public:
  using Base = tvm::ExprFunctor<z3::expr(const Expr&)>;
  using Self = Z3Prover::Impl;

  AnalyzerObj* analyzer;
  /// @brief Z3 context owning every handle of this prover.
  // Null until the solver materializes; Materialize creates a context private
  // to this prover. Clones copy the raw journal and materialize independently.
  std::shared_ptr<z3::context> ctx;

  /// @brief Z3 solver instance
  std::optional<z3::solver> solver;

  /// @brief Memoized PrimExpr -> slot in z3_pool_. Holds no Z3 handles, so
  /// its pointer-hashed bucket order cannot affect Z3 object lifetime.
  std::unordered_map<PrimExpr, size_t, StructuralHash, prim::ExprDeepEqual> memo_;

  /// @brief Slots owning the memoized Z3 handles, plus a free-slot stack.
  /// Handles are created and released only at fixed points of the execution
  /// path (never in hash-bucket order), so Z3's AST-ID recycling -- and thus
  /// solver behavior under rlimit -- stays deterministic across processes.
  std::vector<std::optional<z3::expr>> z3_pool_;
  std::vector<size_t> free_slots_;

  void MemoPut(const PrimExpr& expr, const z3::expr& z3_expr) {
    auto [it, inserted] = memo_.emplace(expr, 0);
    if (!inserted) return;
    if (free_slots_.empty()) {
      it->second = z3_pool_.size();
      z3_pool_.emplace_back(z3_expr);
    } else {
      it->second = free_slots_.back();
      free_slots_.pop_back();
      z3_pool_[it->second] = z3_expr;
    }
    if (let_depth_ == 0 && !solver_level_memo_keys_.empty()) {
      solver_level_memo_keys_.back().push_back(expr);
    }
  }

  void MemoErase(const PrimExpr& expr) {
    auto it = memo_.find(expr);
    if (it == memo_.end()) return;
    z3_pool_[it->second].reset();
    free_slots_.push_back(it->second);
    memo_.erase(it);
  }

  const z3::expr* MemoGet(const PrimExpr& expr) const {
    auto it = memo_.find(expr);
    return it == memo_.end() ? nullptr : &*z3_pool_[it->second];
  }

  /// @brief Namespace for variable naming
  Namespace ns;

  /// @brief Timeout in milliseconds
  unsigned timeout_ms{UINT_MAX};

  /// @brief Max steps
  unsigned rlimit{UINT_MAX};

  /// @brief Create a z3 solver with custom options
  static z3::solver CreateSolver(z3::context& ctx) {
    z3::solver result(ctx);
    // here we disable model generation to speed up the solving process
    result.set("model", false);
    // ensure determinstic behavior
    result.set("random_seed", (unsigned)42);
    return result;
  }

  Impl(AnalyzerObj* parent) : analyzer(parent) {
    // The solver (and its context) is created lazily (see Materialize).
    // Analyzers are constructed in large numbers as cheap scratch objects,
    // and only a tiny fraction ever reaches the Z3 fallback of CanProve;
    // creating the solver (and translating every IngestBinding into Z3 constraints)
    // eagerly made every Analyzer pay Z3's initialization cost up front.
    // Until the first operation that actually needs the solver,
    // IngestBinding/AddPredicate only journal their arguments into journal_.
    // use rlimit, not timeout to ensure deterministic behavior
    SetRLimit(100000U);
  }

  // Materialize only on a proving/debug query. Journaled bindings are expanded
  // on demand (cone of influence) when referenced by an active predicate or query,
  // avoiding expensive SMT translation of unreferenced Let bindings.
  void Materialize() {
    if (solver) return;
    // The solver gets its own context: verdicts under the deterministic
    // rlimit budget depend on the context's accumulated AST state (ids feed
    // the search heuristics), so sharing a context couples every solver's
    // borderline answers to whichever analyzers happened to materialize
    // before it. A private context makes each analyzer's answers a pure
    // function of its own journal and query history. Unmaterialized provers
    // hold no context (and no Z3 state) at all.
    ctx = std::make_shared<z3::context>();
    solver.emplace(CreateSolver(*ctx));
    if (timeout_ms != UINT_MAX) {
      solver->set("timeout", timeout_ms);
    }
    // The constructor always sets a budget. UINT_MAX is also a valid explicit
    // budget; only zero requests unlimited resources.
    solver->set("rlimit", rlimit);
    entry_asserted_.assign(journal_.size(), false);
    level_start_frame_.clear();
    solver_level_asserted_entries_.assign(1, {});
    solver_level_memo_keys_.assign(1, {});

    size_t num_frames = frame_entry_begin_.size();
    for (size_t f = 0; f < num_frames; ++f) {
      size_t begin = frame_entry_begin_[f];
      size_t end = (f + 1 < num_frames) ? frame_entry_begin_[f + 1] : journal_.size();
      size_t frame_boundary = f + 1;
      in_historical_replay_ = (frame_boundary < num_frames);
      for (size_t i = begin; i < end; ++i) {
        const JournalEntry& entry = journal_[i];
        if (entry.kind == JournalEntry::Constraint) {
          EnsureBindingsForExpr(entry.constraint.value(), frame_boundary);
          EnsureFramePushed(frame_boundary);
          entry_asserted_[i] = true;
          solver_level_asserted_entries_.back().push_back(i);
          ApplyConstraint(entry.constraint.value(), entry.is_assume);
        } else if (MemoGet(entry.var.value().as_or_throw<PrimExpr>()) != nullptr) {
          // A preceding predicate already mentioned this variable; pull its binding in now.
          EnsureBindingsForSeedVars({entry.var.value().get()}, frame_boundary);
        }
      }
    }
    in_historical_replay_ = false;
  }

  /// @brief Create a Free z3 expression from a primitive-valued ExprObj.
  z3::expr Create(const ExprObj* op) {
    // Expression translation only happens with a live solver: every public
    // entry point that can reach a visitor materializes first.
    TVM_FFI_ICHECK(solver.has_value());
    auto ref = ffi::GetRef<Expr>(op).as_or_throw<PrimExpr>();
    PrimType dtype = ref.ty();
    std::string name = ns.GetNewName(ref);
    /// TVM max_val can't handle uint64 max correctly, so we special case it here
    if (dtype.MatchesCode(DLDataTypeCode::kDLBool)) {
      return ctx->bool_const(name.c_str());
    } else {
      z3::expr e = ctx->int_const(name.c_str());
      if (dtype.MatchesCode(DLDataTypeCode::kDLUInt) && dtype.bits() == 64) {
        solver->add(ctx->int_val(0) <= e && e <= ctx->int_val((uint64_t)UINT64_MAX));
      } else {
        auto min_val = min_value(dtype).as_or_throw<IntImm>()->value;
        auto max_val = max_value(dtype).as_or_throw<IntImm>()->value;
        solver->add(IntegerValue(*ctx, min_val) <= e && e <= IntegerValue(*ctx, max_val));
      }
      return e;
    }
  }

  struct JournalEntry {
    enum Kind {
      BindValue,
      BindRange,
      Constraint,
    } kind;
    ffi::Optional<Var> var;
    ffi::Optional<PrimExpr> value;
    ffi::Optional<PrimExpr> begin;
    ffi::Optional<PrimExpr> extent;
    ffi::Optional<PrimExpr> constraint;
    /// Assume-mode constraints keep side-effectful expressions memoized for
    /// the lifetime of their frame.
    bool is_assume = false;
    /// ConstraintContext frame index (0-based) that introduced this entry.
    size_t frame_id = 0;
  };

  /// @brief Ordered premise journal across all accepted ConstraintContext frames.
  std::vector<JournalEntry> journal_;

  /// @brief Starting index in journal_ for each ConstraintContext frame.
  std::vector<size_t> frame_entry_begin_;

  /// @brief Active BindValue / BindRange lookup by VarObj identity -> journal_ index.
  std::unordered_map<const VarObj*, size_t> var_to_journal_;

  /// @brief Parallel to journal_ while solver is materialized: true iff asserted.
  std::vector<bool> entry_asserted_;

  /// @brief Frame count frontier (1-based) for each pushed Z3 solver level (levels 1..N).
  std::vector<size_t> level_start_frame_;

  /// @brief Journal indices asserted at each solver level (0 = base, 1..N = pushed).
  std::vector<std::vector<size_t>> solver_level_asserted_entries_;

  /// @brief Memo keys inserted at each solver level (erased LIFO on pop).
  std::vector<std::vector<PrimExpr>> solver_level_memo_keys_;

  void EnsureFramePushed(size_t frame_boundary) {
    if (frame_boundary == 0) return;
    if (level_start_frame_.empty() || level_start_frame_.back() < frame_boundary) {
      solver->push();
      level_start_frame_.push_back(frame_boundary);
      solver_level_asserted_entries_.emplace_back();
      solver_level_memo_keys_.emplace_back();
    }
  }

  void EnsureBindingsForSeedVars(const std::vector<const VarObj*>& seed_vars,
                                 size_t frame_boundary) {
    if (var_to_journal_.empty() || seed_vars.empty()) return;
    std::vector<size_t> to_assert;
    std::unordered_set<size_t> queued;
    std::vector<const VarObj*> worklist(seed_vars.begin(), seed_vars.end());
    size_t head = 0;
    while (head < worklist.size()) {
      const VarObj* var = worklist[head++];
      auto it = var_to_journal_.find(var);
      if (it == var_to_journal_.end()) continue;
      size_t idx = it->second;
      if (idx >= journal_.size() || journal_[idx].frame_id >= frame_boundary ||
          entry_asserted_[idx] || !queued.insert(idx).second) {
        continue;
      }
      to_assert.push_back(idx);
      const JournalEntry& entry = journal_[idx];
      auto enqueue_expr = [&](const PrimExpr& e) {
        for (const Var& dep : UndefinedVars(e)) {
          worklist.push_back(dep.get());
        }
      };
      if (entry.kind == JournalEntry::BindValue) {
        enqueue_expr(entry.value.value());
      } else if (entry.kind == JournalEntry::BindRange) {
        enqueue_expr(entry.begin.value());
        enqueue_expr(entry.extent.value());
      }
    }
    if (to_assert.empty()) return;
    // Replay needed bindings in original journal order so Z3 AST-IDs stay deterministic.
    std::sort(to_assert.begin(), to_assert.end());
    EnsureFramePushed(frame_boundary);
    for (size_t idx : to_assert) {
      if (entry_asserted_[idx]) continue;
      entry_asserted_[idx] = true;
      solver_level_asserted_entries_.back().push_back(idx);
      const JournalEntry& entry = journal_[idx];
      if (entry.kind == JournalEntry::BindValue) {
        ApplyBindValue(entry.var.value(), entry.value.value());
      } else if (entry.kind == JournalEntry::BindRange) {
        ApplyBindRange(entry.var.value(), entry.begin.value(), entry.extent.value());
      }
    }
  }

  void EnsureBindingsForExpr(const PrimExpr& expr, size_t frame_boundary) {
    if (var_to_journal_.empty()) return;
    ffi::Array<Var> vars = UndefinedVars(expr);
    if (vars.empty()) return;
    std::vector<const VarObj*> seed;
    seed.reserve(vars.size());
    for (const Var& v : vars) seed.push_back(v.get());
    EnsureBindingsForSeedVars(seed, frame_boundary);
  }

  void EnsureBindingsForTempPredicates(const std::vector<Constraint>& predicates,
                                       size_t frame_boundary) {
    if (var_to_journal_.empty() || predicates.empty()) return;
    std::vector<const VarObj*> seed;
    auto collect = [&](const PrimExpr& e) {
      for (const Var& v : UndefinedVars(e)) seed.push_back(v.get());
    };
    for (const Constraint& fact : predicates) {
      if (const auto* binding = fact.as<BindingConstraintObj>()) {
        if (IsZ3SupportedExpr(binding->var.get()) && IsZ3SupportedExpr(binding->value.get())) {
          seed.push_back(binding->var.get());
          collect(binding->value);
        }
      } else if (const auto* predicate = fact.as<PredicateConstraintObj>()) {
        if (IsZ3SupportedExpr(predicate->condition.get())) {
          collect(predicate->condition);
        }
      }
    }
    EnsureBindingsForSeedVars(seed, frame_boundary);
  }

  void EnsureAllBindings(size_t frame_boundary) {
    if (var_to_journal_.empty()) return;
    std::vector<size_t> to_assert;
    for (size_t i = 0; i < journal_.size(); ++i) {
      if (journal_[i].frame_id >= frame_boundary || entry_asserted_[i]) continue;
      if (journal_[i].kind == JournalEntry::BindValue ||
          journal_[i].kind == JournalEntry::BindRange) {
        to_assert.push_back(i);
      }
    }
    if (to_assert.empty()) return;
    EnsureFramePushed(frame_boundary);
    for (size_t idx : to_assert) {
      if (entry_asserted_[idx]) continue;
      entry_asserted_[idx] = true;
      solver_level_asserted_entries_.back().push_back(idx);
      const JournalEntry& entry = journal_[idx];
      if (entry.kind == JournalEntry::BindValue) {
        ApplyBindValue(entry.var.value(), entry.value.value());
      } else if (entry.kind == JournalEntry::BindRange) {
        ApplyBindRange(entry.var.value(), entry.begin.value(), entry.extent.value());
      }
    }
  }

  void BeginFrame() { frame_entry_begin_.push_back(journal_.size()); }

  void PopToFrame(size_t target_frames) {
    TVM_FFI_ICHECK_LE(target_frames, frame_entry_begin_.size());
    if (target_frames == frame_entry_begin_.size()) return;
    size_t target_journal_size = frame_entry_begin_[target_frames];
    for (size_t i = target_journal_size; i < journal_.size(); ++i) {
      if (journal_[i].kind == JournalEntry::BindValue ||
          journal_[i].kind == JournalEntry::BindRange) {
        var_to_journal_.erase(journal_[i].var.value().get());
      }
    }
    journal_.resize(target_journal_size);
    frame_entry_begin_.resize(target_frames);

    if (!solver) return;
    size_t pop_count = 0;
    while (!level_start_frame_.empty() && level_start_frame_.back() > target_frames) {
      for (size_t idx : solver_level_asserted_entries_.back()) {
        if (idx < entry_asserted_.size()) {
          entry_asserted_[idx] = false;
        }
      }
      const auto& keys = solver_level_memo_keys_.back();
      for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
        MemoErase(*it);
      }
      level_start_frame_.pop_back();
      solver_level_asserted_entries_.pop_back();
      solver_level_memo_keys_.pop_back();
      ++pop_count;
    }
    if (pop_count > 0) {
      solver->pop(static_cast<unsigned>(pop_count));
    }
    entry_asserted_.resize(target_journal_size);
  }

  size_t CurrentFrameId() const {
    return frame_entry_begin_.empty() ? 0 : frame_entry_begin_.size() - 1;
  }

  // Context premises append to the active frame. Temporary query predicates never enter journal_.
  void AddPredicate(const PrimExpr& constraint, bool is_assume) {
    size_t idx = journal_.size();
    journal_.push_back(JournalEntry{JournalEntry::Constraint, std::nullopt, std::nullopt,
                                    std::nullopt, std::nullopt, constraint, is_assume,
                                    CurrentFrameId()});
    if (!solver) return;
    entry_asserted_.push_back(false);
    size_t frame_boundary = frame_entry_begin_.size();
    EnsureBindingsForExpr(constraint, frame_boundary);
    EnsureFramePushed(frame_boundary);
    entry_asserted_[idx] = true;
    solver_level_asserted_entries_.back().push_back(idx);
    ApplyConstraint(constraint, is_assume);
  }

  /// @brief Assert the next accepted predicate in the materialized solver.
  void ApplyConstraint(const PrimExpr& constraint, bool is_assume) {
    this->is_assume = is_assume;
    solver->add(VisitBool(constraint));
    this->is_assume = false;
    auto side_effect_exprs = std::move(side_effect_exprs_);
    side_effect_exprs_.clear();
    if (!is_assume) {
      for (const PrimExpr& expr : side_effect_exprs) {
        MemoErase(expr);
      }
    }
    // When is_assume is true, side-effect expressions remain in memo_ until this
    // solver level is popped via solver_level_memo_keys_.
  }

  /// @brief Check trivil bad cases, return true if the expr is a bad case
  /// Z3 prover may take a long time to initialize (at least 200us),
  /// This optimization can speedup 30% of the test cases in our unit tests
  bool CheckTrivilBadCases(const PrimExpr& expr) {
    if (IsFreeNode(expr)) {
      return true;
    }
    auto checkTrivilCmp = [this](const PrimExpr& lhs, const PrimExpr& rhs) {
      if (IsFreeNode(lhs) && rhs->IsInstance<IntImmObj>()) {
        return true;
      }
      if (IsFreeNode(rhs) && lhs->IsInstance<IntImmObj>()) {
        return true;
      }
      if (IsFreeNode(lhs) && IsFreeNode(rhs)) {
        return true;
      }
      // cast(free_var, 'xxx') == constant
      if (auto cast = lhs.as<prim::CastObj>()) {
        if (IsFreeNode(cast->value) && rhs->IsInstance<IntImmObj>()) {
          return true;
        }
      }
      // constant == cast(free_var, 'xxx')
      if (auto cast = rhs.as<prim::CastObj>()) {
        if (IsFreeNode(cast->value) && lhs->IsInstance<IntImmObj>()) {
          return true;
        }
      }
      return false;
    };
    if (auto eq = expr.as<prim::EQObj>()) {
      auto lhs = eq->a;
      auto rhs = eq->b;
      return checkTrivilCmp(lhs, rhs);
    } else if (auto ne = expr.as<prim::NEObj>()) {
      auto lhs = ne->a;
      auto rhs = ne->b;
      return checkTrivilCmp(lhs, rhs);
    }
    return false;
  }

  /// @brief Check if the expression can be proved
  bool CanProve(const PrimExpr& expr, const std::vector<Constraint>& temporary_predicates) {
    // Z3 is only a fallback. Any failure (including z3::exception thrown by the
    // solver) must degrade to "cannot prove" instead of escaping to the caller.
    try {
      if (!IsZ3SupportedExpr(expr.get())) return false;
      // Pull in bindings referenced by the query before the trivial-bad-case check,
      // which consults the memo (IsFreeNode) to recognize bound expressions.
      Materialize();
      size_t cur_frames = frame_entry_begin_.size();
      EnsureBindingsForTempPredicates(temporary_predicates, cur_frames);
      EnsureBindingsForExpr(expr, cur_frames);
      if (temporary_predicates.empty() && CheckTrivilBadCases(expr)) return false;
      EnsureFramePushed(cur_frames);
      z3::expr_vector constr = TemporaryAssumptions(temporary_predicates);
      constr.push_back(!ConvertBool(expr));
      auto result = solver->check(constr);
      return result == z3::unsat;
    } catch (const z3::exception&) {
      // Materialization or translation may have installed only part of the
      // journal. Keep the accepted facts, but never reuse that partial solver;
      // the next proving query must replay them into a fresh context.
      ResetSolver();
      return false;
    }
  }

  // Binding translations are demand-driven: journal the binding now and only
  // translate into Z3 if the variable is already live or later referenced.
  void IngestBinding(const Var& var, const PrimExpr& value, bool allow_override = false) {
    if (!IsZ3SupportedExpr(var.get())) return;
    size_t idx = journal_.size();
    journal_.push_back(JournalEntry{JournalEntry::BindValue, var, value, std::nullopt, std::nullopt,
                                    std::nullopt, false, CurrentFrameId()});
    var_to_journal_[var.get()] = idx;
    if (!solver) return;
    entry_asserted_.push_back(false);
    if (MemoGet(var.as_or_throw<PrimExpr>()) != nullptr) {
      EnsureBindingsForSeedVars({var.get()}, frame_entry_begin_.size());
    }
  }

  void ApplyBindValue(const Var& var, const PrimExpr& value) {
    // A prior query or predicate may already have translated the free variable.
    // Keep that identity and assert its definition; replacing/dropping the memo
    // would disconnect earlier assertions from this additive binding.
    z3::expr var_expr = ConvertInt(var.as_or_throw<PrimExpr>());
    solver->add(var_expr == ConvertInt(value));
  }

  /// @brief Journal a variable range
  void IngestBinding(const Var& var, const Range& range, bool allow_override = false) {
    if (!IsZ3SupportedExpr(var.get())) return;
    size_t idx = journal_.size();
    journal_.push_back(JournalEntry{JournalEntry::BindRange, var, std::nullopt, range->begin,
                                    range->extent, std::nullopt, false, CurrentFrameId()});
    var_to_journal_[var.get()] = idx;
    if (!solver) return;
    entry_asserted_.push_back(false);
    if (MemoGet(var.as_or_throw<PrimExpr>()) != nullptr) {
      EnsureBindingsForSeedVars({var.get()}, frame_entry_begin_.size());
    }
  }

  void ApplyBindRange(const Var& var, const PrimExpr& begin, const PrimExpr& extent) {
    // Reuse an existing free-variable translation so an additive range also
    // constrains occurrences translated by earlier predicates or queries.
    auto var_expr = ConvertInt(var.as_or_throw<PrimExpr>());

    // 2. Add constraint on the placeholder
    //    when min_expr >= max_expr, the range is empty, which is under undefined behavior
    //    instead of adding an unsat constraint, we just skip the range constraint to leave it a
    //    free var
    //
    //    NOTE: begin + extent builds a fresh AddObj that is not folded, so we must
    //    test IsConstInt on begin and extent individually and add the two constants
    //    in C++. Otherwise this fast path is never taken and we always emit the more expensive
    //    symbolic constraint below.
    if (auto min_imm = begin.as<IntImm>(), extent_imm = extent.as<IntImm>();
        min_imm.has_value() && extent_imm.has_value()) {
      const ffi::BigInt& min_value = (*min_imm)->value;
      ffi::BigInt max_value = min_value + (*extent_imm)->value;
      if (min_value < max_value) {
        solver->add(IntegerValue(*ctx, min_value) <= var_expr);
        solver->add(var_expr < IntegerValue(*ctx, max_value));
      }
    } else {
      PrimExpr prim_var = var.as_or_throw<PrimExpr>();
      solver->add(ConvertBool(extent <= 0 || (begin <= prim_var && prim_var < begin + extent)));
    }
  }

  void ResetSolver() {
    // Destroy every Z3 expression before its owning context. Keep only resource
    // configuration and the raw journal, which can be replayed after a failure.
    solver.reset();
    memo_.clear();
    z3_pool_.clear();
    free_slots_.clear();
    side_effect_exprs_.clear();
    entry_asserted_.clear();
    level_start_frame_.clear();
    solver_level_asserted_entries_.clear();
    solver_level_memo_keys_.clear();
    ns = Namespace();
    ctx.reset();
    is_assume = false;
    let_depth_ = 0;
    in_historical_replay_ = false;
  }

  void Reset() {
    ResetSolver();
    journal_.clear();
    frame_entry_begin_.clear();
    var_to_journal_.clear();
  }

  void CopyFrom(const Self& other_) {
    // Copy the complete raw journal, not flattened solver assertions or handles
    // into another context. The independent copy stays lazy and replays in order.
    Reset();
    journal_ = other_.journal_;
    frame_entry_begin_ = other_.frame_entry_begin_;
    var_to_journal_ = other_.var_to_journal_;
    timeout_ms = other_.timeout_ms;
    rlimit = other_.rlimit;
  }

  /// @brief Set timeout in milliseconds
  void SetTimeoutMs(unsigned timeout_ms) {
    this->timeout_ms = timeout_ms;
    if (!solver) return;  // stored; applied when the solver materializes
    solver->set("timeout", timeout_ms);
  }

  /// @brief Set max steps
  void SetRLimit(unsigned rlimit) {
    this->rlimit = rlimit;
    if (!solver) return;  // stored; applied when the solver materializes
    solver->set("rlimit", rlimit);
  }

  // Convert temporary predicates before a solver push: expression memoization
  // may add universally valid dtype bounds, which must outlive cached handles.
  // The predicates themselves remain assumptions and never enter the journal.
  z3::expr_vector TemporaryAssumptions(const std::vector<Constraint>& predicates) {
    z3::expr_vector assumptions(*ctx);
    for (const Constraint& fact : predicates) {
      if (const auto* binding = fact.as<BindingConstraintObj>()) {
        if (IsZ3SupportedExpr(binding->var.get()) && IsZ3SupportedExpr(binding->value.get()))
          assumptions.push_back(ConvertInt(binding->var.as_or_throw<PrimExpr>()) ==
                                ConvertInt(binding->value));
      } else if (const auto* predicate = fact.as<PredicateConstraintObj>()) {
        if (IsZ3SupportedExpr(predicate->condition.get()))
          assumptions.push_back(ConvertBool(predicate->condition));
      }
    }
    return assumptions;
  }

  void AddScopeDebugMsg(std::ostream& ss) {
    ss << "; Entering Scope\n";
    for (const auto& s : journal_) {
      switch (s.kind) {
        case JournalEntry::Constraint:
          ss << "; constraint: " << s.constraint.value() << "\n";
          break;
        case JournalEntry::BindValue:
          ss << "; bind value: " << s.var.value() << " = " << s.value.value() << "\n";
          break;
        case JournalEntry::BindRange:
          ss << "; bind range: " << s.var.value() << " in [" << s.begin.value() << ", "
             << s.begin.value() + s.extent.value() << ")\n";
          break;
      }
    }
  }

  /// @brief Render the current facts and optional proof query, including query-local predicates.
  ffi::String GetSMTLIB2(const ffi::Optional<PrimExpr>& expr,
                         const std::vector<Constraint>& temporary_predicates) {
    try {
      Materialize();
      size_t cur_frames = frame_entry_begin_.size();
      if (expr) {
        EnsureBindingsForTempPredicates(temporary_predicates, cur_frames);
        EnsureBindingsForExpr(*expr, cur_frames);
      } else {
        EnsureAllBindings(cur_frames);
      }
      EnsureFramePushed(cur_frames);
      z3::expr_vector assumptions = TemporaryAssumptions(temporary_predicates);
      if (expr) assumptions.push_back(!ConvertBool(*expr));
      std::stringstream ss;
      ss << "(set-option :timeout " << timeout_ms << ")\n";
      AddScopeDebugMsg(ss);
      if (expr) ss << "; Trying to prove: " << *expr << "\n";
      solver->push();
      solver->add(assumptions);
      ss << solver->to_smt2();
      solver->pop();
      return ss.str();
    } catch (...) {
      // Local Z3 handles have unwound before the context is destroyed. A failed
      // debug query must not leave temporary assertions or a partial translation.
      ResetSolver();
      throw;
    }
  }

  /// @brief Get the statistics of the solver
  ffi::String GetStats() {
    Materialize();
    std::stringstream ss;
    ss << solver->statistics();
    return ss.str();
  }

  ffi::String GetModel(const PrimExpr& expr, const std::vector<Constraint>& temporary_predicates) {
    try {
      Materialize();
      size_t cur_frames = frame_entry_begin_.size();
      EnsureBindingsForTempPredicates(temporary_predicates, cur_frames);
      EnsureBindingsForExpr(expr, cur_frames);
      EnsureFramePushed(cur_frames);
      z3::expr_vector assumptions = TemporaryAssumptions(temporary_predicates);
      assumptions.push_back(!ConvertBool(expr));
      solver->set("model", true);
      solver->push();
      solver->add(assumptions);
      auto result = solver->check();
      ffi::String model_str;
      if (result == z3::sat) {
        z3::model m = solver->get_model();
        std::map<std::string, z3::expr> model_map;
        for (unsigned i = 0; i < m.size(); i++) {
          z3::func_decl d = m[i];
          model_map.emplace(d.name().str(), m.get_const_interp(d));
        }
        std::stringstream ss;
        for (const auto& [k, v] : model_map) {
          ss << "  " << k << " = " << v << "\n";
        }
        model_str = ss.str();
      }
      solver->pop();
      solver->set("model", false);
      return model_str;
    } catch (...) {
      ResetSolver();
      throw;
    }
  }

  /*!
   * \brief Count the number of distinct integer values satisfying current constraints.
   *
   * Uses Z3's model enumeration (AllSAT pattern) to count solutions:
   * 1. Find a satisfying assignment
   * 2. Add a blocking clause to exclude it
   * 3. Repeat until UNSAT
   *
   * \param var The variable to count values for
   * \param max_count Safety limit on enumeration
   * \param min_consecutive Minimum consecutive count requirement (0 to disable)
   * \return Number of satisfying values, -1 on error, -2 if min_consecutive constraint not met
   */
  int64_t CountSatisfyingValues(const Var& var, int64_t max_count, int64_t min_consecutive,
                                const std::vector<Constraint>& temporary_predicates) {
    if (!IsZ3SupportedExpr(var.get())) {
      return -1;
    }

    int64_t count = 0;
    std::vector<int64_t> found_values;
    try {
      Materialize();
      size_t cur_frames = frame_entry_begin_.size();
      EnsureBindingsForTempPredicates(temporary_predicates, cur_frames);
      EnsureBindingsForSeedVars({var.get()}, cur_frames);
      EnsureFramePushed(cur_frames);
      z3::expr_vector assumptions = TemporaryAssumptions(temporary_predicates);
      z3::expr z3_var = ConvertInt(var.as_or_throw<PrimExpr>());
      solver->set("model", true);
      solver->push();
      solver->add(assumptions);

      while (count < max_count) {
        auto result = solver->check();
        if (result != z3::sat) {
          break;  // No more solutions
        }

        z3::model m = solver->get_model();
        z3::expr val_expr = m.eval(z3_var, true);

        // Extract the integer value from Z3 expression
        int64_t val;
        if (val_expr.is_numeral()) {
          val = val_expr.get_numeral_int64();
        } else {
          // If we can't get a concrete value, stop enumeration
          break;
        }

        found_values.push_back(val);
        count++;

        // Add blocking clause: var != val (exclude this solution)
        solver->add(z3_var != ctx->int_val(val));
      }

      solver->pop();
      solver->set("model", false);

      // Clear any side effects from visiting the variable
      for (const auto& expr : side_effect_exprs_) {
        MemoErase(expr);
      }
      side_effect_exprs_.clear();
    } catch (...) {
      ResetSolver();
      throw;
    }

    // Check minimum consecutive constraint if enabled
    if (min_consecutive > 0 && count > 0) {
      // Sort the values to check consecutive groups
      std::sort(found_values.begin(), found_values.end());

      // Check that all values form groups of at least min_consecutive consecutive numbers
      int64_t consecutive_count = 1;
      for (size_t i = 1; i < found_values.size(); i++) {
        if (found_values[i] == found_values[i - 1] + 1) {
          // Consecutive value
          consecutive_count++;
        } else {
          // Gap found, check if the previous group meets the minimum
          if (consecutive_count < min_consecutive) {
            return -2;  // Previous group too small
          }
          consecutive_count = 1;  // Start new group
        }
      }
      // Check the last group
      if (consecutive_count < min_consecutive) {
        return -2;  // Last group too small
      }
    }

    return count;
  }

 private:
  using Z3BinOp = z3::expr (*)(const z3::expr&, const z3::expr&);

  std::vector<PrimExpr> side_effect_exprs_;
  bool is_assume = false;
  int let_depth_ = 0;
  bool in_historical_replay_ = false;

  z3::expr ConvertBool(const PrimExpr& e, bool is_assume = false) {
    this->is_assume = is_assume;
    auto res = VisitBool(e);
    for (auto& expr : side_effect_exprs_) {
      MemoErase(expr);
    }
    side_effect_exprs_.clear();
    this->is_assume = false;
    return res;
  }

  z3::expr ConvertInt(const PrimExpr& e, bool is_assume = false) {
    this->is_assume = is_assume;
    auto res = VisitInt(e);
    for (auto& expr : side_effect_exprs_) {
      MemoErase(expr);
    }
    side_effect_exprs_.clear();
    this->is_assume = false;
    return res;
  }

  /// @brief Visit expression with memoization
  z3::expr Dispatch(const Expr& expr) override {
    PrimExpr e = expr.as_or_throw<PrimExpr>();
    if (const z3::expr* hit = MemoGet(e)) {
      return *hit;
    }
    auto res = Base::Dispatch(e);
    auto side_effect = SideEffect(e);
    if (side_effect <= CallEffectKind::kPure) {
      MemoPut(e, res);
    } else if (side_effect <= CallEffectKind::kReadState) {
      MemoPut(e, res);
      side_effect_exprs_.emplace_back(e);
    } else {
      if (is_assume) {
        MemoPut(e, res);
      }
      side_effect_exprs_.emplace_back(e);
    }
    return res;
  }

  /// @brief Check if the expression is a free node having no constraints
  bool IsFreeNode(const PrimExpr& e) {
    if (memo_.count(e)) {
      return false;
    }
    // Keep the conservative shortcut used when bitwise operations were calls.
    return e->IsInstance<CallObj>() || e->IsInstance<prim::LShiftObj>() ||
           e->IsInstance<prim::RShiftObj>() || e->IsInstance<prim::BitwiseAndObj>() ||
           e->IsInstance<prim::BitwiseOrObj>() || e->IsInstance<prim::BitwiseXorObj>() ||
           e->IsInstance<prim::BitwiseNotObj>() || e->IsInstance<TensorLoadObj>() ||
           (e->IsInstance<prim::CastObj>() &&
            !IsZ3SupportedExpr(e.as_or_throw<prim::Cast>()->value.get()));
  }

  /// @brief Check if the expression type is supported by z3 integer operations.
  static bool IsZ3SupportedExpr(const ExprObj* expr) {
    TVM_FFI_DCHECK(expr != nullptr);
    TVM_FFI_DCHECK(!expr->ExprObj::ty.as<MissingType>().has_value());
    PrimType prim_ty = expr->ExprObj::ty.as_or_throw<PrimType>();
    return (prim_ty->dtype.code == static_cast<uint8_t>(DLDataTypeCode::kDLInt) ||
            prim_ty->dtype.code == static_cast<uint8_t>(DLDataTypeCode::kDLUInt) ||
            prim_ty->dtype.code == static_cast<uint8_t>(DLDataTypeCode::kDLBool)) &&
           prim_ty->dtype.lanes == 1;
  }

  /// @brief Visit the expression and convert it into z3 integer expression
  z3::expr VisitInt(const PrimExpr& expr) {
    auto e = Dispatch(expr);
    if (e.is_bool()) {
      return z3::ite(e, ctx->int_val(1), ctx->int_val(0));
    } else {
      return e;
    }
  }

  /// @brief Visit the expression and convert it into z3 boolean expression
  z3::expr VisitBool(const PrimExpr& e) {
    auto expr = Dispatch(e);
    if (expr.is_bool()) {
      return expr;
    } else {
      return expr != ctx->int_val(0);
    }
  }

  /// @brief Helper function to visit binary arithmetic operations
  z3::expr VisitArith(Z3BinOp signed_op, const ExprObj* op, const PrimExpr& a, const PrimExpr& b) {
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      return signed_op(VisitInt(a), VisitInt(b));
    } else {
      return Create(op);
    }
  }

  /// @brief Helper function for binary arithmetic that wraps on unsigned types
  z3::expr VisitWrappingArith(Z3BinOp arith_op, const ExprObj* op, const PrimExpr& a,
                              const PrimExpr& b) {
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      z3::expr res = arith_op(VisitInt(a), VisitInt(b));
      PrimType ty = op->ty.as_or_throw<PrimType>();
      if (ty.MatchesCode(DLDataTypeCode::kDLUInt) && !AllowUIntAsIndex::Enabled()) {
        z3::expr modulus = IntegerValue(*ctx, ffi::BigInt(1) << ty.bits());
        return z3::mod(res, modulus);
      }
      return res;
    } else {
      return Create(op);
    }
  }

  z3::expr Dispatch_(const prim::LetObj* op) override {
    if (!IsZ3SupportedExpr(op->var.get()) || !IsZ3SupportedExpr(op->value.get())) return Create(op);
    z3::expr value = VisitInt(op->value);
    // A lexical binding must not survive a successful query. Dependent expression
    // translations also change under the binding, so save the whole memo rather
    // than trying to identify dependencies or merely restoring the variable key.
    struct RestoreMemo {
      Impl* self;
      decltype(memo_) memo;
      decltype(z3_pool_) pool;
      decltype(free_slots_) free_slots;
      decltype(side_effect_exprs_) side_effects;
      ~RestoreMemo() {
        --self->let_depth_;
        self->memo_ = std::move(memo);
        self->z3_pool_ = std::move(pool);
        self->free_slots_ = std::move(free_slots);
        self->side_effect_exprs_ = std::move(side_effects);
      }
    } restore{this, memo_, z3_pool_, free_slots_, side_effect_exprs_};
    ++let_depth_;
    memo_.clear();
    z3_pool_.clear();
    free_slots_.clear();
    side_effect_exprs_.clear();
    // Keep free-variable identities connected to the surrounding solver facts.
    // Recompute composite expressions, which may depend on the lexical binding.
    // The name supply remains monotonic so temporary placeholders cannot alias
    // future expressions after restoring the memo.
    for (const auto& [expr, slot] : restore.memo) {
      if (expr.as<VarObj>() && !expr.same_as(op->var)) MemoPut(expr, *restore.pool[slot]);
    }
    if (IsZ3SupportedExpr(op->var.get())) MemoPut(op->var.as_or_throw<PrimExpr>(), value);
    return Dispatch(op->body);
  }
  z3::expr Dispatch_(const prim::CastObj* op) override {
    if (IsZ3SupportedExpr(op->value.get()) && IsZ3SupportedExpr(op)) {
      PrimType src_ty = op->value.ty();
      PrimType dst_ty = op->ty.as_or_throw<PrimType>();
      bool safe_int_widen = src_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                            dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                            src_ty.code() == dst_ty.code() && dst_ty.bits() >= src_ty.bits();
      bool safe_bool_to_int = src_ty.MatchesCode(DLDataTypeCode::kDLBool) &&
                              dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                              (dst_ty.MatchesCode(DLDataTypeCode::kDLUInt) || dst_ty.bits() >= 2);
      if (safe_int_widen || safe_bool_to_int) {
        return VisitInt(op->value);
      }
      if (dst_ty.MatchesCode(DLDataTypeCode::kDLBool)) {
        return VisitBool(op->value);
      }
      if (dst_ty.MatchesCode(DLDataTypeCode::kDLUInt)) {
        z3::expr modulus = IntegerValue(*ctx, ffi::BigInt(1) << dst_ty.bits());
        return z3::mod(VisitInt(op->value), modulus);
      }
      if (dst_ty.MatchesCode(DLDataTypeCode::kDLInt) && dst_ty.bits() >= 2) {
        z3::expr half = IntegerValue(*ctx, ffi::BigInt(1) << (dst_ty.bits() - 1));
        return z3::mod(VisitInt(op->value) + half, 2 * half) - half;
      }
      return Create(op);
    } else {
      // otherwise, we create a new free z3 variable
      return Create(op);
    }
  }
  z3::expr Dispatch_(const VarObj* op) override { return Create(op); }
  z3::expr Dispatch_(const TensorLoadObj* op) override { return Create(op); }
  z3::expr Dispatch_(const prim::MinObj* op) override {
    auto a = VisitInt(op->a);
    auto b = VisitInt(op->b);
    return z3::ite(a < b, a, b);
  }
  z3::expr Dispatch_(const prim::MaxObj* op) override {
    auto a = VisitInt(op->a);
    auto b = VisitInt(op->b);
    return z3::ite(a > b, a, b);
  }
  // TVM Div/Mod are truncated (round toward zero), while Z3's native operator/
  // and operator% are Euclidean. Using the raw operators is unsound once the
  // dividend can be negative, so we implement truncating helpers explicitly.
  static z3::expr truncdiv(const z3::expr& a, const z3::expr& b) {
    z3::expr abs_a = z3::ite(a >= 0, a, -a);
    z3::expr abs_b = z3::ite(b >= 0, b, -b);
    // |a| / |b| is exact (Euclidean == truncated for non-negative operands).
    z3::expr q = abs_a / abs_b;
    return z3::ite((a >= 0) == (b >= 0), q, -q);
  }
  static z3::expr truncmod(const z3::expr& a, const z3::expr& b) {
    // TVM Mod follows the sign of the dividend: a - b * truncdiv(a, b).
    return a - b * truncdiv(a, b);
  }
  static z3::expr floordiv(const z3::expr& a, const z3::expr& b) {
    return z3::ite(b > 0, a / b, -((-a) / b));
  }
  static z3::expr floormod(const z3::expr& a, const z3::expr& b) {
    return z3::ite(b > 0, a % b, -((-a) % b));
  }
  z3::expr Dispatch_(const prim::AddObj* op) override {
    return VisitWrappingArith(z3::operator+, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::SubObj* op) override {
    return VisitWrappingArith(z3::operator-, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::MulObj* op) override {
    return VisitWrappingArith(z3::operator*, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::DivObj* op) override {
    return VisitArith(truncdiv, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::ModObj* op) override {
    return VisitArith(truncmod, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::FloorDivObj* op) override {
    return VisitArith(floordiv, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::FloorModObj* op) override {
    return VisitArith(floormod, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::EQObj* op) override {
    return VisitArith(z3::operator==, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::NEObj* op) override {
    return VisitArith(z3::operator!=, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::LTObj* op) override {
    return VisitArith(z3::operator<, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::LEObj* op) override {
    return VisitArith(z3::operator<=, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::GTObj* op) override {
    return VisitArith(z3::operator>, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::GEObj* op) override {
    return VisitArith(z3::operator>=, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::AndObj* op) override {
    return VisitBool(op->a) && VisitBool(op->b);
  }
  z3::expr Dispatch_(const prim::OrObj* op) override {
    return VisitBool(op->a) || VisitBool(op->b);
  }
  z3::expr Dispatch_(const prim::NotObj* op) override { return !VisitBool(op->a); }
  z3::expr Dispatch_(const prim::SelectObj* op) override {
    return z3::ite(VisitBool(op->condition), VisitInt(op->true_value), VisitInt(op->false_value));
  }
  z3::expr Dispatch_(const IntImmObj* op) override { return IntegerValue(*ctx, op->value); }

  std::optional<z3::expr> TryLowBitMask(const PrimExpr& value, const PrimExpr& mask,
                                        unsigned bit_width) {
    auto imm_opt = mask.as<IntImm>();
    if (!imm_opt.has_value() || bit_width == 0 || bit_width > 64) return std::nullopt;
    auto val_opt = (*imm_opt)->value.as<int64_t>();
    if (!val_opt.has_value() || *val_opt < 0) return std::nullopt;

    // A mask of k low bits is 2^k - 1. Use unsigned arithmetic so that
    // INT64_MAX + 1 is representable as the modulus.
    uint64_t modulus = static_cast<uint64_t>(*val_opt) + 1;
    if ((modulus & (modulus - 1)) != 0) return std::nullopt;

    // The bit-vector path interprets its result as signed. When the mask
    // clears the sign bit, x & (2^k - 1) equals x mod 2^k even for negative x.
    if (modulus > (uint64_t{1} << (bit_width - 1))) return std::nullopt;
    return z3::mod(VisitInt(value), ctx->int_val(modulus));
  }

  z3::expr Dispatch_(const prim::BitwiseAndObj* op) override {
    unsigned bit_width = std::max(op->a.ty().bits(), op->b.ty().bits());
    if (IsZ3SupportedExpr(op->a.get()) && IsZ3SupportedExpr(op->b.get())) {
      if (auto masked = TryLowBitMask(op->a, op->b, bit_width)) return *masked;
      if (auto masked = TryLowBitMask(op->b, op->a, bit_width)) return *masked;
    }
    return VisitBitwiseOp(z3::operator&, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::BitwiseOrObj* op) override {
    return VisitBitwiseOp(z3::operator|, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::BitwiseXorObj* op) override {
    return VisitBitwiseOp(z3::operator^, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::LShiftObj* op) override {
    return VisitShiftOp(z3::shl, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::RShiftObj* op) override {
    const PrimExpr& a = op->a;
    const PrimExpr& b = op->b;
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      unsigned bit_width = std::max(a.ty().bits(), b.ty().bits());
      std::optional<int64_t> shift_amount;
      if (auto b_imm = b.as<IntImm>(); b_imm.has_value()) {
        shift_amount = (*b_imm)->value.as<int64_t>();
      }
      if (a.ty().MatchesCode(DLDataTypeCode::kDLInt) && shift_amount.has_value() &&
          0 <= *shift_amount && *shift_amount < bit_width && bit_width <= 64) {
        // Both powers of two fit in uint64_t. Wrap the unbounded input to its
        // signed value before dividing to model an arithmetic right shift.
        z3::expr a_expr = VisitInt(a);
        z3::expr half_range = ctx->int_val(uint64_t{1} << (bit_width - 1));
        z3::expr signed_value = z3::mod(a_expr + half_range, 2 * half_range) - half_range;
        return signed_value / ctx->int_val(uint64_t{1} << *shift_amount);
      }
    }
    if (a.ty().MatchesCode(DLDataTypeCode::kDLInt)) {
      return VisitShiftOp(z3::ashr, op, a, b);
    }
    return VisitShiftOp(z3::lshr, op, a, b);
  }

  z3::expr Dispatch_(const CallObj* op) override {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3 &&
        IsZ3SupportedExpr(op->args[1].get()) && IsZ3SupportedExpr(op->args[2].get())) {
      // tir.if_then_else(cond, a, b) is a select-like ternary.
      return z3::ite(VisitBool(op->args[0].as_or_throw<PrimExpr>()),
                     VisitInt(op->args[1].as_or_throw<PrimExpr>()),
                     VisitInt(op->args[2].as_or_throw<PrimExpr>()));
    } else {
      // For other call nodes, create a free variable
      return Create(op);
    }
  }

  /// @brief Helper function to visit binary bitwise operations
  z3::expr VisitBitwiseOp(z3::expr (*op_func)(const z3::expr&, const z3::expr&), const ExprObj* op,
                          const PrimExpr& a, const PrimExpr& b) {
    unsigned bit_width = std::max(a.ty().bits(), b.ty().bits());

    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      // For &, |, ^ on proven non-negative bounded operands in [0, 2^k) with
      // k < bit_width, all bits at index >= k are zero in both operands and in
      // the result (including the sign bit), so k-bit unsigned BV is bit-exact
      // and avoids expensive wide int2bv/bv2int coupling in Z3's LIA solver.
      if (let_depth_ == 0 && !in_historical_replay_ && bit_width > 1 && bit_width <= 64) {
        ConstIntBound a_bd = analyzer->const_int_bound(a);
        ConstIntBound b_bd = analyzer->const_int_bound(b);
        if (a_bd->min_value >= 0 && b_bd->min_value >= 0 &&
            a_bd->max_value != ConstIntBound::kPosInf &&
            b_bd->max_value != ConstIntBound::kPosInf) {
          uint64_t upper = static_cast<uint64_t>(std::max(a_bd->max_value, b_bd->max_value));
          unsigned narrow_width =
              std::max<unsigned>(1U, static_cast<unsigned>(std::bit_width(upper)));
          if (narrow_width < bit_width) {
            return z3::bv2int(op_func(z3::int2bv(narrow_width, VisitInt(a)),
                                      z3::int2bv(narrow_width, VisitInt(b))),
                              /*is_signed=*/false);
          }
        }
      }
      bool is_signed = op->ty.as_or_throw<PrimType>().MatchesCode(DLDataTypeCode::kDLInt);
      return z3::bv2int(
          op_func(z3::int2bv(bit_width, VisitInt(a)), z3::int2bv(bit_width, VisitInt(b))),
          is_signed);
    } else {
      return Create(op);
    }
  }

  /// @brief Helper function to visit unary bitwise not operation
  z3::expr Dispatch_(const prim::BitwiseNotObj* op) override {
    const PrimExpr& a = op->a;

    if (IsZ3SupportedExpr(a.get())) {
      // Cast integer to bit-vector, apply bitwise not, then cast back.
      unsigned bit_width = a.ty().bits();
      z3::expr a_int = VisitInt(a);
      z3::expr a_bv = z3::int2bv(bit_width, a_int);
      bool is_signed = op->ty.as_or_throw<PrimType>().MatchesCode(DLDataTypeCode::kDLInt);
      return z3::bv2int(~a_bv, is_signed);
    } else {
      return Create(op);
    }
  }

  /// @brief Helper function to visit shift operations
  z3::expr VisitShiftOp(z3::expr (*op_func)(const z3::expr&, const z3::expr&), const ExprObj* op,
                        const PrimExpr& a, const PrimExpr& b) {
    // Shift operations require integer types for both operands
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      z3::expr a_expr = VisitInt(a);
      z3::expr b_expr = VisitInt(b);

      // Rely on Z3's native bit-vector shift behavior. We must NOT add hard
      // assertions such as `b_expr >= 0` to the solver here: solver.add() has no
      // matching push/pop in this path, so the assertion would permanently
      // poison the shared solver and make all subsequent unrelated proofs about
      // `b` unsound.
      unsigned bit_width = std::max(a.ty().bits(), b.ty().bits());
      z3::expr a_bv = z3::int2bv(bit_width, a_expr);
      z3::expr b_bv = z3::int2bv(bit_width, b_expr);

      // Perform the shift in bit-vector domain, then cast back to int.
      z3::expr result_bv = op_func(a_bv, b_bv);
      bool is_signed = op->ty.as_or_throw<PrimType>().MatchesCode(DLDataTypeCode::kDLInt);
      return z3::bv2int(result_bv, is_signed);
    } else {
      return Create(op);
    }
  }

  z3::expr DispatchDefault_(const Object* op) override {
    // Z3 is a best-effort fallback that runs only after the native analyzers
    // have already failed. An unsupported node must not crash the build, so we
    // model it as a fresh unconstrained free variable, which keeps the proof
    // sound (it can only make CanProve more conservative).
    return Create(static_cast<const ExprObj*>(op));
  }
};

TVM_TIRX_DLL bool Z3Prover::IsEnabled() const { return true; }
TVM_TIRX_DLL bool Z3Prover::CanProve(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->CanProve(expr, detail::TempConstraintScope::Query(impl_->analyzer));
}
void Z3Prover::IngestBinding(const Var& var, const Range& new_range) {
  return impl_->IngestBinding(var, new_range, true);
}
void Z3Prover::IngestBinding(const Var& var, const PrimExpr& expr) {
  return impl_->IngestBinding(var, expr, true);
}
void Z3Prover::IngestPredicate(const PrimExpr& constraint, bool is_assume) {
  impl_->AddPredicate(constraint, is_assume);
}
ffi::String Z3Prover::GetSMTLIB2(const ffi::Optional<PrimExpr> expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->GetSMTLIB2(expr, detail::TempConstraintScope::Query(impl_->analyzer));
}
void Z3Prover::SetTimeoutMs(unsigned timeout_ms) { impl_->SetTimeoutMs(timeout_ms); }
void Z3Prover::SetRLimit(unsigned max_step) { impl_->SetRLimit(max_step); }
void Z3Prover::Reset() {
  // Drop journal, solver, translations and names together; retain resource limits.
  impl_->Reset();
}
void Z3Prover::BeginFrame() { impl_->BeginFrame(); }
void Z3Prover::PopToFrame(size_t frame_count) { impl_->PopToFrame(frame_count); }

void Z3Prover::CopyFrom(const Z3Prover& other) { impl_->CopyFrom(*other.impl_); }
ffi::String Z3Prover::GetStats() {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->GetStats();
}
ffi::String Z3Prover::GetModel(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->GetModel(expr, detail::TempConstraintScope::Query(impl_->analyzer));
}
TVM_TIRX_DLL int64_t Z3Prover::CountSatisfyingValues(const Var& var, int64_t max_count,
                                                     int64_t min_consecutive) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->CountSatisfyingValues(var, max_count, min_consecutive,
                                      detail::TempConstraintScope::Query(impl_->analyzer));
}
Z3Prover::Z3Prover(AnalyzerObj* parent) : impl_(std::make_unique<Impl>(parent)) {}
TVM_TIRX_DLL Z3Prover::~Z3Prover() = default;

}  // namespace tvm::sym

#else  // TVM_USE_Z3

#include <tvm/ir/prim/expr.h>
#include <tvm/sym/analyzer.h>

#include "constraint_helpers.h"
#include "tvm/ffi/string.h"
#include "tvm/ir/expr.h"

namespace tvm::sym {

using namespace ffi;

// Stub implementation used when Z3 support is not built. All proving queries
// conservatively report "cannot prove" while keeping the public API available.
class Z3Prover::Impl {
 public:
  explicit Impl(AnalyzerObj* owner) : analyzer(owner) {}
  AnalyzerObj* analyzer;
};

TVM_TIRX_DLL bool Z3Prover::IsEnabled() const { return false; }
TVM_TIRX_DLL bool Z3Prover::CanProve(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return false;
}
void Z3Prover::IngestBinding(const Var& var, const Range& new_range) {}
void Z3Prover::IngestBinding(const Var& var, const PrimExpr& expr) {}
void Z3Prover::IngestPredicate(const PrimExpr& constraint, bool is_assume) {}
ffi::String Z3Prover::GetSMTLIB2(const ffi::Optional<PrimExpr> expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return "; Z3 Prover is disabled.";
}
void Z3Prover::SetTimeoutMs(unsigned timeout_ms) {}
void Z3Prover::SetRLimit(unsigned rlimit) {}
ffi::String Z3Prover::GetModel(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return "; Z3 Prover is disabled.";
}
TVM_TIRX_DLL int64_t Z3Prover::CountSatisfyingValues(const Var& var, int64_t max_count,
                                                     int64_t min_consecutive) {
  detail::TempConstraintScope query(impl_->analyzer);
  return -1;  // Z3 disabled, return error
}

void Z3Prover::Reset() {
  // The disabled backend has no context-derived state.
}
void Z3Prover::BeginFrame() {}
void Z3Prover::PopToFrame(size_t frame_count) {}
void Z3Prover::CopyFrom(const Z3Prover& other) {}
ffi::String Z3Prover::GetStats() {
  detail::TempConstraintScope query(impl_->analyzer);
  return "; Z3 Prover is disabled.";
}
Z3Prover::Z3Prover(AnalyzerObj* parent) : impl_(std::make_unique<Impl>(parent)) {}
TVM_TIRX_DLL Z3Prover::~Z3Prover() = default;

}  // namespace tvm::sym

#endif  // TVM_USE_Z3
