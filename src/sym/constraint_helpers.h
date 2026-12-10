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
 * \file sym/constraint_helpers.h
 * \brief Shared constraint derivation for arithmetic and statement simplifiers.
 */
#ifndef TVM_SYM_CONSTRAINT_HELPERS_H_
#define TVM_SYM_CONSTRAINT_HELPERS_H_

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/with_context.h>
#include <tvm/sym/analyzer.h>

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace sym {
namespace detail {

enum class CompareKind { kEQ, kLT, kLE, kGT, kGE };

inline void AppendFloorDivConstraints(const prim::FloorDivObj* div, const IntImm& k,
                                      CompareKind kind, std::vector<PrimExpr>* out) {
  auto divisor = div->b.as<IntImm>();
  if (!divisor.has_value() || (*divisor)->value <= 0) return;

  PrimType dtype = div->a.ty();
  ffi::BigInt lo_value = k->value * (*divisor)->value;
  ffi::BigInt hi_value = (k->value + 1) * (*divisor)->value;
  // Derived proof boundaries must not wrap in the expression's integer type.
  bool is_signed = dtype.MatchesCode(DLDataTypeCode::kDLInt);
  ffi::BigInt limit = ffi::BigInt(1) << (dtype.bits() - is_signed);
  ffi::BigInt minimum = is_signed ? -limit : ffi::BigInt(0);
  if (lo_value < minimum || lo_value >= limit || hi_value < minimum || hi_value >= limit) return;
  PrimExpr lo = IntImm(dtype, lo_value);
  PrimExpr hi = IntImm(dtype, hi_value);

  switch (kind) {
    case CompareKind::kEQ:
      out->push_back(div->a >= lo);
      out->push_back(div->a < hi);
      break;
    case CompareKind::kLT:
      out->push_back(div->a < lo);
      break;
    case CompareKind::kLE:
      out->push_back(div->a < hi);
      break;
    case CompareKind::kGT:
      out->push_back(div->a >= hi);
      break;
    case CompareKind::kGE:
      out->push_back(div->a >= lo);
      break;
  }
}

inline CompareKind InvertCompare(CompareKind kind) {
  switch (kind) {
    case CompareKind::kEQ:
      return CompareKind::kEQ;
    case CompareKind::kLT:
      return CompareKind::kGT;
    case CompareKind::kLE:
      return CompareKind::kGE;
    case CompareKind::kGT:
      return CompareKind::kLT;
    case CompareKind::kGE:
      return CompareKind::kLE;
  }
  return CompareKind::kEQ;
}

inline void CollectFloorDivConstraintsFromCompare(const PrimExpr& lhs, const PrimExpr& rhs,
                                                  CompareKind kind, std::vector<PrimExpr>* out) {
  if (const auto* div = lhs.as<prim::FloorDivObj>()) {
    if (auto value = rhs.as<IntImm>(); value.has_value())
      AppendFloorDivConstraints(div, *value, kind, out);
  }
  if (const auto* div = rhs.as<prim::FloorDivObj>()) {
    if (auto value = lhs.as<IntImm>(); value.has_value()) {
      AppendFloorDivConstraints(div, *value, InvertCompare(kind), out);
    }
  }
}

inline void CollectDerivedConstraintFacts(const PrimExpr& condition, std::vector<PrimExpr>* out) {
  if (const auto* and_node = condition.as<prim::AndObj>()) {
    CollectDerivedConstraintFacts(and_node->a, out);
    CollectDerivedConstraintFacts(and_node->b, out);
    return;
  }
  if (const auto* and_node = condition.as<prim::BitwiseAndObj>()) {
    if (and_node->a.ty().MatchesElementType(DLDataTypeCode::kDLBool, 8) &&
        and_node->b.ty().MatchesElementType(DLDataTypeCode::kDLBool, 8)) {
      CollectDerivedConstraintFacts(and_node->a, out);
      CollectDerivedConstraintFacts(and_node->b, out);
      return;
    }
  }
  if (const auto* eq = condition.as<prim::EQObj>()) {
    CollectFloorDivConstraintsFromCompare(eq->a, eq->b, CompareKind::kEQ, out);
  } else if (const auto* lt = condition.as<prim::LTObj>()) {
    CollectFloorDivConstraintsFromCompare(lt->a, lt->b, CompareKind::kLT, out);
  } else if (const auto* le = condition.as<prim::LEObj>()) {
    CollectFloorDivConstraintsFromCompare(le->a, le->b, CompareKind::kLE, out);
  } else if (const auto* gt = condition.as<prim::GTObj>()) {
    CollectFloorDivConstraintsFromCompare(gt->a, gt->b, CompareKind::kGT, out);
  } else if (const auto* ge = condition.as<prim::GEObj>()) {
    CollectFloorDivConstraintsFromCompare(ge->a, ge->b, CompareKind::kGE, out);
  }
}

// Query entry and lexical assumptions share a length/truncate guard. Neither
// predicates nor Let bindings mutate retained backend state. Only this helper
// accesses Analyzer internals; backends receive a read-only view of the list.
class TempConstraintScope {
 public:
  explicit TempConstraintScope(AnalyzerObj* analyzer)
      : analyzer_(analyzer), mark_(analyzer->temp_constraints_.size()) {
    ++analyzer_->active_queries_;
  }
  TempConstraintScope(const TempConstraintScope&) = delete;
  TempConstraintScope& operator=(const TempConstraintScope&) = delete;
  ~TempConstraintScope() {
    analyzer_->temp_constraints_.erase(analyzer_->temp_constraints_.begin() + mark_,
                                       analyzer_->temp_constraints_.end());
    --analyzer_->active_queries_;
  }
  static const std::vector<Constraint>& Query(const AnalyzerObj* analyzer) {
    return analyzer->temp_constraints_;
  }
  static ffi::Optional<PrimExpr> FindBinding(const AnalyzerObj* analyzer, const Var& var) {
    if (!analyzer) return std::nullopt;
    const auto& temp = analyzer->temp_constraints_;
    for (auto it = temp.rbegin(); it != temp.rend(); ++it) {
      if (const auto* binding = it->as<BindingConstraintObj>();
          binding && binding->var.same_as(var)) {
        return binding->value;
      }
    }
    ffi::Optional<PrimExpr> result;
    if (analyzer->last_snapshot_.defined()) {
      analyzer->last_snapshot_->ForEach([&](const Constraint& fact) {
        if (const auto* binding = fact.as<BindingConstraintObj>();
            binding && binding->var.same_as(var)) {
          result = binding->value;
        }
      });
    }
    return result;
  }
  void AddPredicate(const PrimExpr& condition) {
    // Normalize against the incoming environment before exposing the new facts.
    for (const PrimExpr& fact : analyzer_->PreparePredicate(condition))
      analyzer_->temp_constraints_.push_back(PredicateConstraint(fact));
  }
  void AddBinding(const Var& var, const PrimExpr& value) {
    if (SideEffect(value) > CallEffectKind::kPure) return;
    // Let definitions use distinct SSA identities; evaluate the RHS in the outer scope.
    PrimExpr simplified = analyzer_->Simplify(value);
    if (!simplified.same_as(var))
      analyzer_->temp_constraints_.push_back(BindingConstraint(var, simplified));
  }

 private:
  AnalyzerObj* analyzer_;
  size_t mark_;
};

inline bool HasPotentiallyNonMonotoneOp(const PrimExpr& expr,
                                        const AnalyzerObj* analyzer = nullptr) {
  std::unordered_set<const VarObj*> visited_vars;
  std::unordered_map<const VarObj*, PrimExpr> let_bindings;
  std::function<bool(const PrimExpr&)> check = [&](const PrimExpr& cur) -> bool {
    return ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
               cur,
               [&](const Expr& node) -> ffi::Expected<ffi::WalkResult> {
                 if (const auto* let = node.as<prim::LetObj>()) {
                   if (check(let->value)) {
                     return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                   }
                   const VarObj* var_ptr = let->var.get();
                   auto prev_it = let_bindings.find(var_ptr);
                   ffi::Optional<PrimExpr> prev_binding;
                   if (prev_it != let_bindings.end()) {
                     prev_binding = prev_it->second;
                   }
                   bool was_visited = visited_vars.erase(var_ptr) > 0;
                   let_bindings.insert_or_assign(var_ptr, let->value);
                   bool body_has = check(let->body);
                   if (prev_binding.has_value()) {
                     let_bindings.insert_or_assign(var_ptr, *prev_binding);
                   } else {
                     let_bindings.erase(var_ptr);
                   }
                   if (was_visited) {
                     visited_vars.insert(var_ptr);
                   } else {
                     visited_vars.erase(var_ptr);
                   }
                   if (body_has) {
                     return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                   }
                   return ffi::WalkResult::Skip();
                 } else if (const auto* var_node = node.as<VarObj>()) {
                   if (visited_vars.insert(var_node).second) {
                     auto let_it = let_bindings.find(var_node);
                     if (let_it != let_bindings.end()) {
                       if (check(let_it->second)) {
                         return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                       }
                     } else if (analyzer != nullptr) {
                       if (auto bound = TempConstraintScope::FindBinding(
                               analyzer, ffi::GetRef<Var>(var_node))) {
                         if (check(*bound)) {
                           return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                         }
                       }
                     }
                   }
                 } else if (const auto* cast = node.as<prim::CastObj>()) {
                   PrimType src_ty = cast->value.ty();
                   PrimType dst_ty = cast->ty.as_or_throw<PrimType>();
                   bool safe_int_widen =
                       src_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                       dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                       src_ty.code() == dst_ty.code() && dst_ty.bits() >= src_ty.bits();
                   bool safe_bool_to_int =
                       src_ty.MatchesCode(DLDataTypeCode::kDLBool) &&
                       dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                       (dst_ty.MatchesCode(DLDataTypeCode::kDLUInt) || dst_ty.bits() >= 2);
                   if (!safe_int_widen && !safe_bool_to_int) {
                     return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                   }
                 } else if (node->IsInstance<prim::BitwiseAndObj>() ||
                            node->IsInstance<prim::BitwiseOrObj>() ||
                            node->IsInstance<prim::BitwiseXorObj>() ||
                            node->IsInstance<prim::BitwiseNotObj>() ||
                            node->IsInstance<prim::LShiftObj>() ||
                            node->IsInstance<prim::RShiftObj>()) {
                   PrimType ty = static_cast<const ExprObj*>(node.get())->ty.as_or_throw<PrimType>();
                   if (!ty.MatchesCode(DLDataTypeCode::kDLBool)) {
                     return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                   }
                 } else if (const auto* mod = node.as<prim::ModObj>()) {
                   PrimType ty = mod->ty.as_or_throw<PrimType>();
                   if (!ty.MatchesCode(DLDataTypeCode::kDLUInt)) {
                     return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                   }
                 } else if (!AllowUIntAsIndex::Enabled() &&
                            (node->IsInstance<prim::AddObj>() ||
                             node->IsInstance<prim::SubObj>() ||
                             node->IsInstance<prim::MulObj>())) {
                   PrimType ty = static_cast<const ExprObj*>(node.get())->ty.as_or_throw<PrimType>();
                   if (ty.MatchesCode(DLDataTypeCode::kDLUInt)) {
                     return ffi::WalkResult::Interrupt(ffi::VisitInterrupt(node));
                   }
                 }
                 return ffi::WalkResult::Advance();
               })
        .has_value();
  };
  return check(expr);
}

}  // namespace detail
}  // namespace sym
}  // namespace tvm

#endif  // TVM_SYM_CONSTRAINT_HELPERS_H_
