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
 * \file tvm/sym/analyzer.cc
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>

#include <algorithm>
#include <limits>
#include <unordered_set>

#include "const_fold.h"
#include "constraint_helpers.h"
#include "product_normal_form.h"

namespace tvm {
namespace sym {

thread_local int AllowUIntAsIndex::depth_ = 0;

bool AllowUIntAsIndex::Enabled() { return depth_ > 0; }

void AllowUIntAsIndex::EnterWithScope() { ++depth_; }

void AllowUIntAsIndex::ExitWithScope() {
  TVM_FFI_ICHECK(depth_ > 0) << "AllowUIntAsIndex exit without a matching enter";
  --depth_;
}

AnalyzerObj::AnalyzerObj()
    : const_int_bound(this),
      modular_set(this),
      rewrite_simplify(this),
      canonical_simplify(this),
      int_set(this),
      z3_prover(this) {
  // Capture the compilation default now, even if Z3 materializes only after
  // this PassContext exits. Explicit per-analyzer settings can still override it.
  if (auto limit = transform::PassContext::Current()->GetConfig<int64_t>("sym.z3_rlimit")) {
    int64_t value = limit.value();
    TVM_FFI_CHECK(value >= 0 && value <= std::numeric_limits<unsigned>::max(), ValueError)
        << "sym.z3_rlimit must be between 0 and " << std::numeric_limits<unsigned>::max();
    z3_prover.SetRLimit(static_cast<unsigned>(value));
  }
}

void AnalyzerObj::SetZ3DefaultFallback(bool enabled) { z3_default_fallback_ = enabled; }

ConstraintContext AnalyzerObj::GetConstraintContext() const {
  // Never return the sealed internal position: callers may extend this child.
  return last_snapshot_->Snapshot();
}

namespace detail {
namespace {
// Non-empty prefix segment in a ConstraintContext ancestor chain.
struct ContextSegment {
  const ConstraintContextObj* source;
  int64_t prefix;
};

// Compute the shared prefix length (LCA) between two flattened context chains.
int64_t CommonPrefixLength(const std::vector<ContextSegment>& lhs,
                           const std::vector<ContextSegment>& rhs) {
  int64_t common = 0;
  size_t i = 0;
  while (i < lhs.size() && i < rhs.size() && lhs[i].source == rhs[i].source) {
    if (lhs[i].prefix == rhs[i].prefix) {
      common += lhs[i].prefix;
      ++i;
    } else {
      common += std::min(lhs[i].prefix, rhs[i].prefix);
      break;
    }
  }
  return common;
}
}  // namespace
}  // namespace detail

void AnalyzerObj::SyncConstraintContext(const ConstraintContext& context) {
  TVM_FFI_CHECK(!synchronizing_ && active_queries_ == 0, RuntimeError)
      << "Cannot synchronize an Analyzer during its active query or synchronization";

  auto collect_segments = [](const ConstraintContextObj* source, int64_t prefix,
                             std::vector<detail::ContextSegment>* out) {
    out->clear();
    while (source != nullptr) {
      if (prefix > 0) {
        out->push_back(detail::ContextSegment{source, prefix});
      }
      prefix = source->parent_prefix_size_;
      source = source->parent_.get();
    }
    std::reverse(out->begin(), out->end());
    int64_t total = 0;
    for (const detail::ContextSegment& seg : *out) total += seg.prefix;
    return total;
  };
  auto for_each_in_range = [](const std::vector<detail::ContextSegment>& segments, int64_t begin,
                              int64_t end, auto&& f) {
    if (begin >= end) return;
    int64_t offset = 0;
    for (const detail::ContextSegment& seg : segments) {
      int64_t seg_end = offset + seg.prefix;
      if (seg_end > begin && offset < end) {
        int64_t lo = std::max<int64_t>(0, begin - offset);
        int64_t hi = std::min<int64_t>(seg.prefix, end - offset);
        for (int64_t idx = lo; idx < hi; ++idx) {
          const Constraint constraint = seg.source->constraints_[idx];
          f(constraint);
        }
      }
      offset = seg_end;
      if (offset >= end) break;
    }
  };

  std::vector<detail::ContextSegment> old_segments;
  std::vector<detail::ContextSegment> next_segments;
  int64_t old_total =
      collect_segments(last_snapshot_.get(), last_snapshot_->LocalSize(), &old_segments);
  int64_t next_total = collect_segments(context.get(), context->LocalSize(), &next_segments);
  int64_t common = detail::CommonPrefixLength(old_segments, next_segments);
  if (common == old_total && common == next_total) return;

  // Stable Var identities have one definition in a premise environment.
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual> definitions;
  for_each_in_range(next_segments, 0, next_total, [&](const Constraint& fact) {
    ffi::Optional<Var> var;
    if (const auto* binding = fact.as<BindingConstraintObj>()) var = binding->var;
    if (const auto* range = fact.as<RangeConstraintObj>()) var = range->var;
    if (var)
      TVM_FFI_CHECK(definitions.insert(*var).second, ValueError)
          << "A constraint context cannot redefine variable " << *var;
  });

  ConstraintContext next = context->Snapshot();  // One shared capture per change.
  synchronizing_ = true;
  if (common == old_total) {
    // Purely additive transition (including multi-hop snapshots): append delta to all backends.
    for_each_in_range(next_segments, old_total, next_total, [&](const Constraint& fact) {
      z3_prover.BeginFrame();
      IngestConstraint(fact, /*include_z3=*/true);
    });
  } else {
    // Roll back Z3 incrementally to the shared LCA prefix instead of destroying its context.
    z3_prover.PopToFrame(static_cast<size_t>(common));
    // Reset native backends before ordered replay so peers agree on the valid prefix.
    const_int_bound.Reset();
    modular_set.Reset();
    rewrite_simplify.Reset();
    canonical_simplify.Reset();
    int_set.Reset();
    for_each_in_range(next_segments, 0, common, [&](const Constraint& fact) {
      IngestConstraint(fact, /*include_z3=*/false);
    });
    for_each_in_range(next_segments, common, next_total, [&](const Constraint& fact) {
      z3_prover.BeginFrame();
      IngestConstraint(fact, /*include_z3=*/true);
    });
  }
  last_snapshot_ = std::move(next);
  synchronizing_ = false;
  // An exception ends this analyzer's lifetime; partially updated state is not reusable.
}

void AnalyzerObj::IngestBinding(const Var& var, const PrimExpr& expr, bool include_z3) {
  PrimExpr value = canonical_simplify(expr);
  value = rewrite_simplify(value);
  const_int_bound.IngestBinding(var, value);
  modular_set.IngestBinding(var, value);
  rewrite_simplify.IngestBinding(var, value, expr);
  canonical_simplify.IngestBinding(var, value);
  int_set.IngestBinding(var, value);
  if (include_z3) z3_prover.IngestBinding(var, expr);
}

void AnalyzerObj::IngestBinding(const Var& var, const Range& range, bool include_z3) {
  if (prim::IsOne(range->extent)) {
    IngestBinding(var, range->begin, include_z3);
  } else {
    const_int_bound.IngestBinding(var, range);
    int_set.IngestBinding(var, range);
    rewrite_simplify.IngestBinding(var, range);
    if (include_z3) z3_prover.IngestBinding(var, range);
  }
}

namespace {
// Collectors retain syntax, including branch-likelihood annotations. Their truth
// is the wrapped predicate's truth; remove only the annotation in the analyzer's
// derived input, without changing the captured premise or the transformed IR.
PrimExpr PredicateTruth(const PrimExpr& expression) {
  if (const auto* call = expression.as<CallObj>();
      call && call->op.same_as(prim::likely_op()) && call->args.size() == 1) {
    if (auto argument = call->args[0].as<PrimExpr>()) return PredicateTruth(*argument);
  }
  if (const auto* op = expression.as<prim::NotObj>()) return prim::Not(PredicateTruth(op->a));
  if (const auto* op = expression.as<prim::AndObj>())
    return PredicateTruth(op->a) && PredicateTruth(op->b);
  if (const auto* op = expression.as<prim::OrObj>())
    return PredicateTruth(op->a) || PredicateTruth(op->b);
  if (!expression.ty().MatchesCode(DLDataTypeCode::kDLBool))
    return expression != IntImm(expression.ty(), 0);
  return expression;
}
}  // namespace

void AnalyzerObj::IngestConstraint(const Constraint& fact, bool include_z3) {
  if (const auto* binding = fact.as<BindingConstraintObj>()) {
    // A captured mutable load is data, not an enduring substitution to a future load.
    if (SideEffect(binding->value) <= CallEffectKind::kPure)
      IngestBinding(binding->var, binding->value, include_z3);
  } else if (const auto* range = fact.as<RangeConstraintObj>()) {
    if (SideEffect(range->range->begin) <= CallEffectKind::kPure &&
        SideEffect(range->range->extent) <= CallEffectKind::kPure)
      IngestBinding(range->var, range->range, include_z3);
  } else if (const auto* predicate = fact.as<PredicateConstraintObj>()) {
    const bool is_assume = predicate->assume_always;
    const auto facts = PreparePredicate(predicate->condition, is_assume);
    for (const PrimExpr& condition : facts) {
      if (SideEffect(condition) <= CallEffectKind::kPure) {
        const_int_bound.IngestPredicate(condition);
        modular_set.IngestPredicate(condition);
        int_set.IngestPredicate(condition);
      }
      rewrite_simplify.IngestPredicate(condition, is_assume);
      if (include_z3) z3_prover.IngestPredicate(condition, is_assume);
    }
  }
}

std::vector<PrimExpr> AnalyzerObj::PreparePredicate(const PrimExpr& predicate,
                                                    bool allow_effectful) {
  // Non-assume predicates containing effectful reads or calls are conservatively
  // ignored because subsequent evaluations may observe different values.
  // Explicit assume_always predicates are forwarded to assume-aware backends.
  if (!allow_effectful && SideEffect(predicate) > CallEffectKind::kPure) return {};
  PrimType type = predicate.ty();
  if (!type.IsScalar() ||
      !(type.MatchesCode(DLDataTypeCode::kDLBool) || type.MatchesCode(DLDataTypeCode::kDLInt) ||
        type.MatchesCode(DLDataTypeCode::kDLUInt)))
    return {};
  // Normalize against the previous valid prefix before installing this fact
  // in any backend. In particular, !(i != 0) must reach bounds as i == 0;
  // simplifying after installation could prove the premise itself true and
  // discard the useful literal. Scalar integer guards use nonzero truth.
  PrimExpr original = PredicateTruth(predicate);
  PrimExpr condition = rewrite_simplify(original);
  // Bounds and literal matching also use exact expression structure. Keep the
  // original truth alongside its normalized equivalent so canonical and
  // rewrite queries can both recognize the premise. Compute both before any
  // backend ingests either; otherwise normalization can erase the premise.
  std::vector<PrimExpr> facts{original};
  detail::CollectDerivedConstraintFacts(original, &facts);
  if (!condition.same_as(original)) {
    facts.push_back(condition);
    detail::CollectDerivedConstraintFacts(condition, &facts);
  }
  return facts;
}

bool AnalyzerObj::CanProveGreaterEqual(const PrimExpr& expr, int64_t lower_bound) {
  if (const auto* ptr = expr.as<IntImmObj>()) {
    return ptr->value >= lower_bound;
  }
  auto bd = this->const_int_bound(this->rewrite_simplify(expr));
  if (bd->min_value >= lower_bound) return true;
  return false;
}

bool AnalyzerObj::CanProveLess(const PrimExpr& expr, int64_t upper_bound) {
  if (const auto* ptr = expr.as<IntImmObj>()) {
    return ptr->value < upper_bound;
  }
  auto bd = this->const_int_bound(this->rewrite_simplify(expr));
  if (bd->max_value < upper_bound) return true;
  return false;
}

bool AnalyzerObj::CanProveEqual(const PrimExpr& lhs, const PrimExpr& rhs) {
  const auto* clhs = lhs.as<IntImmObj>();
  const auto* crhs = rhs.as<IntImmObj>();
  if (clhs && crhs) return clhs->value == crhs->value;
  if (prim::is_pos_inf(lhs) || prim::is_neg_inf(lhs) || prim::is_pos_inf(rhs) ||
      prim::is_neg_inf(rhs)) {
    return lhs.same_as(rhs);
  }
  PrimExpr difference = lhs - rhs;
  return CanProve(difference == prim::MakeConst(difference.ty(), 0));
}

bool AnalyzerObj::CanProveLessEqualThanSymbolicShapeValue(const PrimExpr& lhs,
                                                          const PrimExpr& shape) {
  if (this->CanProve(lhs <= shape, ProofStrength::kSymbolicBound)) return true;
  // no need to do further attempt if shape is already a constant.
  if (prim::IsConstInt(shape)) return false;
  // collect constant scale and ignore symbolic part
  // so 32 * n => cscale = 32
  ffi::BigInt cscale = 1;
  auto fcollect = [&](const PrimExpr& expr) {
    if (auto* ptr = expr.as<IntImmObj>()) {
      cscale *= ptr->value;
    }
  };
  UnpackReduction<prim::MulObj>(shape, fcollect);
  cscale = cscale < 0 ? -cscale : cscale;
  int value_bits = shape.ty().bits() - shape.ty().MatchesCode(DLDataTypeCode::kDLInt);
  if (cscale >= (ffi::BigInt(1) << value_bits)) return false;
  PrimExpr const_shape_bound = IntImm(shape.ty(), cscale);
  if (this->CanProve(lhs <= const_shape_bound, ProofStrength::kSymbolicBound)) return true;
  return false;
}

bool AnalyzerObj::CanProve(const PrimExpr& expr, ProofStrength strength) {
  // Avoid potentially expensive simplification unless required.
  if (const auto* ptr = expr.as<IntImmObj>()) {
    return ptr->value != 0;
  }
  PrimExpr simplified = Simplify(expr);
  const auto* as_int = simplified.as<IntImmObj>();
  if (as_int) return as_int->value != 0;

  // Structured boolean reasoning for Not/Or/And (and bitwise counterparts on bool).
  if (const auto* not_node = simplified.as<prim::NotObj>()) {
    const PrimExpr& a = not_node->a;
    if (const auto* p = a.as<prim::LTObj>()) {
      return CanProve(prim::GE(p->a, p->b), strength);
    }
    if (const auto* p = a.as<prim::LEObj>()) {
      return CanProve(prim::GT(p->a, p->b), strength);
    }
    if (const auto* p = a.as<prim::GTObj>()) {
      return CanProve(prim::LE(p->a, p->b), strength);
    }
    if (const auto* p = a.as<prim::GEObj>()) {
      return CanProve(prim::LT(p->a, p->b), strength);
    }
    if (const auto* p = a.as<prim::EQObj>()) {
      return CanProve(prim::NE(p->a, p->b), strength);
    }
    if (const auto* p = a.as<prim::NEObj>()) {
      return CanProve(prim::EQ(p->a, p->b), strength);
    }
    if (const auto* or_node = a.as<prim::OrObj>()) {
      return CanProve(prim::And(prim::Not(or_node->a), prim::Not(or_node->b)), strength);
    }
    if (const auto* and_node = a.as<prim::AndObj>()) {
      return CanProve(prim::Or(prim::Not(and_node->a), prim::Not(and_node->b)), strength);
    }
    if (a.ty().MatchesCode(DLDataTypeCode::kDLBool)) {
      if (const auto* bor = a.as<prim::BitwiseOrObj>()) {
        return CanProve(prim::And(prim::Not(bor->a), prim::Not(bor->b)), strength);
      }
      if (const auto* band = a.as<prim::BitwiseAndObj>()) {
        return CanProve(prim::Or(prim::Not(band->a), prim::Not(band->b)), strength);
      }
    }
    if (const auto* inner_not = a.as<prim::NotObj>()) {
      return CanProve(inner_not->a, strength);
    }
    if (const auto* a_const = Simplify(a).as<IntImmObj>(); a_const && a_const->value == 0) {
      return true;
    }
  }
  if (const auto* or_node = simplified.as<prim::OrObj>()) {
    if (CanProve(or_node->a, strength) || CanProve(or_node->b, strength)) {
      return true;
    }
  }
  if (const auto* and_node = simplified.as<prim::AndObj>()) {
    if (CanProve(and_node->a, strength) && CanProve(and_node->b, strength)) {
      return true;
    }
  }
  if (simplified.ty().MatchesCode(DLDataTypeCode::kDLBool)) {
    if (const auto* bor = simplified.as<prim::BitwiseOrObj>()) {
      if (CanProve(bor->a, strength) || CanProve(bor->b, strength)) {
        return true;
      }
    }
    if (const auto* band = simplified.as<prim::BitwiseAndObj>()) {
      if (CanProve(band->a, strength) && CanProve(band->b, strength)) {
        return true;
      }
    }
    if (const auto* bnot = simplified.as<prim::BitwiseNotObj>()) {
      return CanProve(prim::Not(bnot->a), strength);
    }
  }
  if (strength >= ProofStrength::kSymbolicBound) {
    // NOTE: we intentionally only pattern match common bound predicate i < bound
    // and put this implementation at the top-level.
    // This is to avoid repeatitive calling of this function
    // that causes speed issues.
    // This strategy can only be called from top-level and not from sub-analyzers.
    ffi::Optional<PrimExpr> pos_diff;
    int lower_bound = 0;
    if (const auto* ptr_lt = expr.as<prim::LTObj>()) {
      pos_diff = ptr_lt->b - ptr_lt->a;
      lower_bound = 1;
    }
    if (const auto* ptr_le = expr.as<prim::LEObj>()) {
      pos_diff = ptr_le->b - ptr_le->a;
      lower_bound = 0;
    }
    if (const auto* ptr_gt = expr.as<prim::GTObj>()) {
      pos_diff = ptr_gt->a - ptr_gt->b;
      lower_bound = 1;
    }
    if (const auto* ptr_ge = expr.as<prim::GEObj>()) {
      pos_diff = ptr_ge->a - ptr_ge->b;
      lower_bound = 0;
    }
    if (pos_diff && (!pos_diff.value().ty().MatchesCode(DLDataTypeCode::kDLUInt) ||
                     AllowUIntAsIndex::Enabled())) {
      IntSet iset = this->int_set(this->Simplify(pos_diff.value()));
      if (iset.HasLowerBound()) {
        ConstIntBound relaxed_lower_bound = this->const_int_bound(this->Simplify(iset.min()));
        if (relaxed_lower_bound->min_value >= lower_bound) return true;
      }
    }
  }

  // Native analysis runs first. Explicit stronger queries retain the Z3 fallback
  // even when it is disabled for default queries from recursive simplification.
  if ((z3_default_fallback_ || strength >= ProofStrength::kSymbolicBound) &&
      z3_prover.CanProve(simplified)) {
    return true;
  }
  return false;
}

PrimExpr AnalyzerObj::Simplify(const PrimExpr& expr, int steps) {
  PrimExpr res = expr;

  // Always starts with a canonical simplification, as some structural property
  // of an expression might be destroyed by rewrite simplification.
  res = this->canonical_simplify(res);

  for (int i = 0; i < steps; ++i) {
    if (prim::IsConstInt(res)) {
      return res;
    }
    if (i % 2 == 0) {
      res = this->rewrite_simplify(res);
    } else {
      res = this->canonical_simplify(res);
    }
  }

  return res;
}

Analyzer AnalyzerObj::Clone() const {
  Analyzer cloned;
  cloned->SetZ3DefaultFallback(z3_default_fallback_);
  cloned->const_int_bound.CopyFrom(this->const_int_bound);
  cloned->modular_set.CopyFrom(this->modular_set);
  cloned->rewrite_simplify.CopyFrom(this->rewrite_simplify);
  cloned->canonical_simplify.CopyFrom(this->canonical_simplify);
  cloned->int_set.CopyFrom(this->int_set);
  cloned->z3_prover.CopyFrom(this->z3_prover);
  cloned->last_snapshot_ = last_snapshot_;
  return cloned;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::ObjectDef<AnalyzerObj>();
  refl::GlobalDef()
      .def("sym.Analyzer", []() { return Analyzer(); })
      .def("sym.AnalyzerClone", [](Analyzer analyzer) { return analyzer->Clone(); })
      .def_method("sym.AnalyzerSetZ3DefaultFallback", &AnalyzerObj::SetZ3DefaultFallback)
      .def_method("sym.AnalyzerSyncConstraintContext", &AnalyzerObj::SyncConstraintContext)
      .def_method("sym.AnalyzerGetConstraintContext", &AnalyzerObj::GetConstraintContext)
      .def("sym.AnalyzerConstIntBound",
           [](Analyzer analyzer, const PrimExpr& expr) { return analyzer->const_int_bound(expr); })

      .def("sym.AnalyzerConstIntBoundIsBound",
           [](Analyzer analyzer, const Var& var) { return analyzer->const_int_bound.IsBound(var); })

      .def("sym.AnalyzerModularSet",
           [](Analyzer analyzer, const PrimExpr& expr) { return analyzer->modular_set(expr); })
      .def("sym.AnalyzerSimplify", [](Analyzer analyzer, const PrimExpr& expr,
                                      int steps) { return analyzer->Simplify(expr, steps); })
      .def("sym.AnalyzerRewriteSimplify",
           [](Analyzer analyzer, const PrimExpr& expr) { return analyzer->rewrite_simplify(expr); })
      .def("sym.AnalyzerGetRewriteSimplifyStats",
           [](Analyzer analyzer) { return analyzer->rewrite_simplify.GetStatsCounters(); })
      .def("sym.AnalyzerResetRewriteSimplifyStats",
           [](Analyzer analyzer) { analyzer->rewrite_simplify.ResetStatsCounters(); })
      .def("sym.AnalyzerCanonicalSimplify",
           [](Analyzer analyzer, const PrimExpr& expr) {
             return analyzer->canonical_simplify(expr);
           })
      .def("sym.AnalyzerIntSet",
           [](Analyzer analyzer, const PrimExpr& expr,
              ffi::Optional<ffi::Map<Var, IntSet>> opt_dom_map) {
             if (opt_dom_map.has_value()) {
               return analyzer->int_set(expr, opt_dom_map.value());
             }
             return analyzer->int_set(expr);
           })

      .def("sym.AnalyzerCanProve",
           [](Analyzer analyzer, const PrimExpr& expr, int strength) {
             return analyzer->CanProve(expr, static_cast<ProofStrength>(strength));
           })
      .def("sym.AnalyzerEnterAllowUintAsIndex",
           []() {
             // With has a noexcept(false) destructor, so it cannot use make_shared.
             auto ctx = std::shared_ptr<With<AllowUIntAsIndex>>(new With<AllowUIntAsIndex>());
             return ffi::Function::FromPacked(
                 [ctx](ffi::PackedArgs, ffi::Any*) mutable { ctx.reset(); });
           })
      .def("sym.AnalyzerSetMaximumRewriteSteps",
           [](Analyzer analyzer, int64_t maximum) {
             analyzer->rewrite_simplify.SetMaximumRewriteSteps(maximum);
           })

      .def_method("sym.AnalyzerCanProveEqual", &AnalyzerObj::CanProveEqual)
      .def("sym.AnalyzerTryCompare",
           [](Analyzer analyzer, const PrimExpr& lhs, const PrimExpr& rhs) {
             return static_cast<int64_t>(analyzer->rewrite_simplify.TryCompare(lhs, rhs));
           })
      .def("sym.AnalyzerIsZ3Enabled",
           [](Analyzer analyzer) { return analyzer->z3_prover.IsEnabled(); })
      .def("sym.AnalyzerGetSMTLIB2",
           [](Analyzer analyzer, ffi::Optional<PrimExpr> expr) {
             return analyzer->z3_prover.GetSMTLIB2(expr);
           })
      .def("sym.AnalyzerSetZ3TimeoutMs",
           [](Analyzer analyzer, int64_t timeout_ms) {
             analyzer->z3_prover.SetTimeoutMs(static_cast<unsigned>(timeout_ms));
           })
      .def("sym.AnalyzerSetZ3RLimit",
           [](Analyzer analyzer, int64_t rlimit) {
             analyzer->z3_prover.SetRLimit(static_cast<unsigned>(rlimit));
           })
      .def("sym.AnalyzerGetZ3Stats",
           [](Analyzer analyzer) { return analyzer->z3_prover.GetStats(); });

  ::tvm::transform::PassContext::RegisterConfigOption<int64_t>("sym.z3_rlimit");
}

}  // namespace sym
}  // namespace tvm
