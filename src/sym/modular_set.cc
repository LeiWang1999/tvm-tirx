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
 * \file modular_set.cc
 * \brief Modular set analysis
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/const_fold.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/sym/analyzer.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

#include "constraint_helpers.h"

namespace tvm {
namespace sym {
using namespace tvm::prim;

namespace {
int64_t ExtendedEuclidean(int64_t a, int64_t b, int64_t* x, int64_t* y) {
  // Extended Euclidean algorithm
  // if a < 0, the problem can be convert into
  // |a|* (-x) + b * y = gcd(|a|, b)
  //
  // initial condition:
  // a * 0 + b * 1 = b
  // a * 1 + b * 0 = a
  int64_t s = 0, old_s = 1;
  int64_t r = b, old_r = a >= 0 ? a : -a;
  // Iteration (r2 < r1):
  // a * x1 + b * y1 = r1
  // a * x2 + b * y2 = r2
  // The above two eqs can derive the following eq (q = r1 / r2)
  // a * (x1 - x2 * q) + b * (y1 - y2 * q) = r1 - r2 * q = r3
  // Because r3 < r2, the iteration can eventually terminate
  while (r != 0) {
    int64_t q = old_r / r;
    int64_t tmp = old_r;
    old_r = r;
    r = tmp - q * r;
    tmp = old_s;
    old_s = s;
    s = tmp - q * s;
  }

  *x = a >= 0 ? old_s : -old_s;
  if (b != 0) {
    *y = (old_r - (*x) * a) / b;
  } else {
    *y = 1;
  }

  return old_r;
}

bool AddOverflow(int64_t a, int64_t b, int64_t* out) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
    return true;
  }
  *out = a + b;
  return false;
}

bool SubOverflow(int64_t a, int64_t b, int64_t* out) {
  if ((b < 0 && a > std::numeric_limits<int64_t>::max() + b) ||
      (b > 0 && a < std::numeric_limits<int64_t>::min() + b)) {
    return true;
  }
  *out = a - b;
  return false;
}

bool MulOverflow(int64_t a, int64_t b, int64_t* out) {
  if (a == 0 || b == 0) {
    *out = 0;
    return false;
  }
  bool negative = (a < 0) != (b < 0);
  uint64_t ua = a < 0 ? (0ULL - static_cast<uint64_t>(a)) : static_cast<uint64_t>(a);
  uint64_t ub = b < 0 ? (0ULL - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
  uint64_t max_pos = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  uint64_t limit = negative ? (max_pos + 1) : max_pos;
  if (ua > limit / ub) {
    return true;
  }
  uint64_t prod = ua * ub;
  *out = negative ? static_cast<int64_t>(0ULL - prod) : static_cast<int64_t>(prod);
  return false;
}

int64_t ModPos(int64_t x, int64_t m) {
  int64_t r = x % m;
  return r < 0 ? r + m : r;
}
}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() { ModularSetObj::RegisterReflection(); }

ModularSet::ModularSet(int64_t coeff, int64_t base) {
  auto node = ffi::make_object<ModularSetObj>();
  node->coeff = coeff;
  node->base = base;
  // finish construction.
  data_ = std::move(node);
}

// Pattern A (RM): auto-default repr from reflection produces
// "sym.ModularSet(coeff=..., base=...)"

ModularSet MakeModularSet(int64_t coeff, int64_t base) { return ModularSet(coeff, base); }

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("sym.ModularSet", MakeModularSet);
}

// internal entry for const int bound
struct ModularSetAnalyzer::Entry {
  int64_t coeff{1};
  int64_t base{0};

  Entry() = default;

  Entry(int64_t coeff, int64_t base) {
    if (coeff < 0) {
      // `analyzer->canonical_simplify()` can generate expressions with
      // negative coefficients (e.g. simplifying `floormod(-i, 2)`
      // into `floormod(i, -2) * -1`).  When this happens, the
      // ModularSet may enter a constraint based on this expression.
      //
      // Handling a negative coeff uses the same sign convention as
      // canonical_simplify, requiring that
      // `floormod(var, coeff) == -floormod(var, -coeff)`.
      coeff *= -1;
      base *= -1;
    }
    this->coeff = coeff;
    if (coeff != 0) {
      base = base % coeff;
      if (base < 0) base += coeff;
    }
    this->base = base;
  }

  bool is_const() const { return coeff == 0; }

  bool operator==(const Entry& other) const { return coeff == other.coeff && base == other.base; }

  bool operator==(const ModularSet& other) const {
    return other.defined() && coeff == other->coeff && base == other->base;
  }
};

class ModularSetAnalyzer::Impl final
    : public tvm::ExprFunctor<ModularSetAnalyzer::Entry(const Expr&)> {
 public:
  AnalyzerObj* owner() const { return parent_; }

  explicit Impl(AnalyzerObj* parent) : parent_(parent) {}

  void SetBinding(const Var& var, const ModularSet& info, bool allow_override) {
    if (!allow_override) {
      auto it = var_map_.find(var);
      if (it != var_map_.end()) {
        TVM_FFI_ICHECK(it->second == info)
            << "Trying to update var \'" << var << "\'"
            << " with a different const bound: "
            << "original=" << ModularSet(it->second.coeff, it->second.base) << ", new=" << info;
      }
    }
    var_map_[var] = Entry(info->coeff, info->base);
  }

  // Detect useful constraints and use them in the analysis scope.
  void AddPredicate(const PrimExpr& constraint) {
    if (auto fact = DetectPredicate(constraint)) UpdateByIntersect(fact->first, fact->second);
  }

  static std::optional<std::pair<Var, Entry>> DetectPredicate(const PrimExpr& constraint) {
    PVar<Var> var;
    PVar<IntImm> coeff, base;
    // pattern match interesting constraints
    if ((truncmod(var, coeff) == base).Match(constraint) ||
        (floormod(var, coeff) == base).Match(constraint)) {
      if (auto c = coeff.Eval()->value.as<int64_t>(), b = base.Eval()->value.as<int64_t>();
          c.has_value() && b.has_value()) {
        return std::pair{var.Eval(), Entry(*c, *b)};
      }
    }
    if ((var == base).Match(constraint) || (base == var).Match(constraint)) {
      if (auto b = base.Eval()->value.as<int64_t>(); b.has_value()) {
        // Entry represents coeff * n + base: coefficient 0 fixes the value to
        // base, whereas coefficient 1 would admit every integer.
        return std::pair{var.Eval(), Entry(0, *b)};
      }
    }
    return std::nullopt;
  }

  // Override visitor behaviors
  Entry DispatchDefault_(const ffi::Object* op) final { return Everything(); }

  Entry Dispatch_(const prim::LetObj* op) final {
    detail::TempConstraintScope scope(parent_);
    scope.AddBinding(op->var, op->value);
    return Dispatch(op->body);
  }

  Entry Dispatch_(const prim::CastObj* op) final {
    Entry a = Dispatch(op->value);
    if (a.coeff == 1 && a.base == 0) return a;
    PrimType src_ty = op->value.ty();
    PrimType dst_ty = op->ty.as_or_throw<PrimType>();
    if (!src_ty.IsScalar() || !dst_ty.IsScalar()) return Everything();
    if (src_ty == dst_ty) return a;

    auto is_int_or_bool = [](const PrimType& ty) {
      return ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) ||
             ty.MatchesCode(DLDataTypeCode::kDLBool);
    };
    if (!is_int_or_bool(dst_ty) && !dst_ty.MatchesCode(DLDataTypeCode::kDLFloat)) {
      return Everything();
    }
    if (!is_int_or_bool(src_ty) && !src_ty.MatchesCode(DLDataTypeCode::kDLFloat)) {
      return Everything();
    }

    if (src_ty.MatchesCode(DLDataTypeCode::kDLFloat) ||
        dst_ty.MatchesCode(DLDataTypeCode::kDLFloat)) {
      if (!parent_) return Everything();
      ConstIntBound bound = parent_->const_int_bound(op->value);
      if (bound->min_value > bound->max_value || bound->min_value == ConstIntBound::kNegInf ||
          bound->max_value == ConstIntBound::kPosInf) {
        return Everything();
      }
      auto exact_float_range = [](const PrimType& float_ty, int64_t lo, int64_t hi) {
        int64_t exact_limit = 0;
        if (float_ty.bits() >= 64) {
          exact_limit = int64_t{1} << 53;
        } else if (float_ty.bits() >= 32) {
          exact_limit = int64_t{1} << 24;
        } else if (float_ty.bits() >= 16) {
          exact_limit = int64_t{1} << 11;
        } else {
          return false;
        }
        return lo >= -exact_limit && hi <= exact_limit;
      };
      if (src_ty.MatchesCode(DLDataTypeCode::kDLFloat) &&
          !exact_float_range(src_ty, bound->min_value, bound->max_value)) {
        return Everything();
      }
      if (dst_ty.MatchesCode(DLDataTypeCode::kDLFloat) &&
          !exact_float_range(dst_ty, bound->min_value, bound->max_value)) {
        return Everything();
      }
      if (is_int_or_bool(dst_ty) &&
          (!prim::detail::IsRepresentable(ffi::BigInt(bound->min_value), dst_ty) ||
           !prim::detail::IsRepresentable(ffi::BigInt(bound->max_value), dst_ty))) {
        return Everything();
      }
      return a;
    }

    if (dst_ty.MatchesCode(DLDataTypeCode::kDLBool)) {
      if (a.is_const()) {
        return Entry(0, a.base != 0 ? 1 : 0);
      }
      if (parent_) {
        ConstIntBound bound = parent_->const_int_bound(op->value);
        if (bound->min_value <= bound->max_value && bound->min_value >= 0 &&
            bound->max_value <= 1) {
          return a;
        }
      }
      return Everything();
    }

    bool safe_int_widen =
        src_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
        dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
        ((src_ty.code() == dst_ty.code() && dst_ty.bits() >= src_ty.bits()) ||
         (src_ty.MatchesCode(DLDataTypeCode::kDLUInt) &&
          dst_ty.MatchesCode(DLDataTypeCode::kDLInt) && dst_ty.bits() > src_ty.bits()));
    bool safe_bool_to_int = src_ty.MatchesCode(DLDataTypeCode::kDLBool) &&
                            dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                            (dst_ty.MatchesCode(DLDataTypeCode::kDLUInt) || dst_ty.bits() >= 2);
    if (safe_int_widen || safe_bool_to_int) {
      return a;
    }

    if (a.is_const()) {
      if (dst_ty.bits() < 64) {
        uint64_t mask = (uint64_t{1} << dst_ty.bits()) - 1;
        uint64_t uval = static_cast<uint64_t>(a.base) & mask;
        if (dst_ty.MatchesCode(DLDataTypeCode::kDLInt)) {
          uint64_t sign_bit = uint64_t{1} << (dst_ty.bits() - 1);
          int64_t wrapped =
              (uval & sign_bit) ? static_cast<int64_t>(uval | ~mask) : static_cast<int64_t>(uval);
          return Entry(0, wrapped);
        }
        return Entry(0, static_cast<int64_t>(uval));
      }
      if (prim::detail::IsRepresentable(ffi::BigInt(a.base), dst_ty)) {
        return a;
      }
      return Everything();
    }

    if (parent_) {
      ConstIntBound bound = parent_->const_int_bound(op->value);
      if (bound->min_value <= bound->max_value) {
        bool min_ok = false;
        bool max_ok = false;
        if (bound->min_value > ConstIntBound::kNegInf) {
          min_ok = prim::detail::IsRepresentable(ffi::BigInt(bound->min_value), dst_ty);
        } else if (src_ty.MatchesCode(DLDataTypeCode::kDLInt) &&
                   dst_ty.MatchesCode(DLDataTypeCode::kDLInt) && dst_ty.bits() >= src_ty.bits()) {
          min_ok = true;
        }
        if (bound->max_value < ConstIntBound::kPosInf) {
          max_ok = prim::detail::IsRepresentable(ffi::BigInt(bound->max_value), dst_ty);
        } else if (src_ty.MatchesCode(DLDataTypeCode::kDLInt) &&
                   dst_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                   dst_ty.bits() >= 64) {
          max_ok = true;
        }
        if (min_ok && max_ok) {
          return a;
        }
      }
    }

    if (a.coeff > 0) {
      uint64_t coeff_u = static_cast<uint64_t>(a.coeff);
      uint64_t pow2_coeff = coeff_u & (0ULL - coeff_u);
      if (dst_ty.bits() < 63) {
        uint64_t mod = uint64_t{1} << dst_ty.bits();
        if (pow2_coeff >= mod) {
          uint64_t mask = mod - 1;
          uint64_t uval = static_cast<uint64_t>(a.base) & mask;
          if (dst_ty.MatchesCode(DLDataTypeCode::kDLInt)) {
            uint64_t sign_bit = uint64_t{1} << (dst_ty.bits() - 1);
            int64_t wrapped =
                (uval & sign_bit) ? static_cast<int64_t>(uval | ~mask) : static_cast<int64_t>(uval);
            return Entry(0, wrapped);
          }
          return Entry(0, static_cast<int64_t>(uval));
        }
        return Entry(static_cast<int64_t>(pow2_coeff), a.base);
      }
      return Entry(static_cast<int64_t>(pow2_coeff), a.base);
    }
    return Everything();
  }

  static Entry WrapUIntEntry(PrimType dtype, int pow2_shift, uint64_t base_u) {
    if (dtype.bits() < 64) {
      uint64_t mask = (uint64_t{1} << dtype.bits()) - 1;
      if (pow2_shift >= dtype.bits()) {
        return Entry(0, static_cast<int64_t>(base_u & mask));
      }
      uint64_t pow2 = uint64_t{1} << pow2_shift;
      return Entry(static_cast<int64_t>(pow2), static_cast<int64_t>(base_u & (pow2 - 1)));
    }
    if (pow2_shift >= 64) {
      if (base_u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Entry(0, static_cast<int64_t>(base_u));
      }
      return Everything();
    }
    int clamped_shift = std::min(pow2_shift, 62);
    uint64_t pow2 = uint64_t{1} << clamped_shift;
    return Entry(static_cast<int64_t>(pow2), static_cast<int64_t>(base_u & (pow2 - 1)));
  }

  Entry Dispatch_(const IntImmObj* op) final {
    if (auto value = op->value.as<int64_t>(); value.has_value()) return Entry(0, *value);
    return Everything();
  }

  Entry Dispatch_(const prim::AddObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    int64_t coeff = std::gcd(a.coeff, b.coeff);
    if (dtype.MatchesCode(DLDataTypeCode::kDLUInt) && !AllowUIntAsIndex::Enabled()) {
      int pow2_shift = std::countr_zero(static_cast<uint64_t>(coeff));
      uint64_t base_u = static_cast<uint64_t>(a.base) + static_cast<uint64_t>(b.base);
      return WrapUIntEntry(dtype, pow2_shift, base_u);
    }
    if (coeff == 0) {
      int64_t sum = 0;
      if (AddOverflow(a.base, b.base, &sum)) return Everything();
      return Entry(0, sum);
    }
    uint64_t sum =
        static_cast<uint64_t>(ModPos(a.base, coeff)) + static_cast<uint64_t>(ModPos(b.base, coeff));
    int64_t rem = static_cast<int64_t>(sum % static_cast<uint64_t>(coeff));
    return Entry(coeff, rem);
  }

  Entry Dispatch_(const prim::SubObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    int64_t coeff = std::gcd(a.coeff, b.coeff);
    if (dtype.MatchesCode(DLDataTypeCode::kDLUInt) && !AllowUIntAsIndex::Enabled()) {
      int pow2_shift = std::countr_zero(static_cast<uint64_t>(coeff));
      uint64_t base_u = static_cast<uint64_t>(a.base) - static_cast<uint64_t>(b.base);
      return WrapUIntEntry(dtype, pow2_shift, base_u);
    }
    if (coeff == 0) {
      int64_t diff = 0;
      if (SubOverflow(a.base, b.base, &diff)) return Everything();
      return Entry(0, diff);
    }
    int64_t ra = ModPos(a.base, coeff);
    int64_t rb = ModPos(b.base, coeff);
    int64_t rem = ra >= rb ? (ra - rb) : (ra + (coeff - rb));
    return Entry(coeff, rem);
  }

  Entry Dispatch_(const prim::MulObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    if (dtype.MatchesCode(DLDataTypeCode::kDLUInt) && !AllowUIntAsIndex::Enabled()) {
      int cp = std::countr_zero(static_cast<uint64_t>(a.coeff));
      int cq = std::countr_zero(static_cast<uint64_t>(b.coeff));
      int cn = std::countr_zero(static_cast<uint64_t>(a.base));
      int cm = std::countr_zero(static_cast<uint64_t>(b.base));
      int pow2_shift = std::min({64, cp + cq, cp + cm, cn + cq});
      uint64_t base_u = static_cast<uint64_t>(a.base) * static_cast<uint64_t>(b.base);
      return WrapUIntEntry(dtype, pow2_shift, base_u);
    }
    // Simplification rule, x, y, z are in Z
    // (p x + n) (q y + m)
    // -> pq xy + pm x + qn y + mn
    // -> pq z + pm x + qn y + mn
    int64_t pq = 0, pm = 0, qn = 0, mn = 0;
    if (MulOverflow(a.coeff, b.coeff, &pq) || MulOverflow(a.coeff, b.base, &pm) ||
        MulOverflow(a.base, b.coeff, &qn) || MulOverflow(a.base, b.base, &mn)) {
      return Everything();
    }
    int64_t coeff = std::gcd(pq, std::gcd(pm, qn));
    return Entry(coeff, mn);
  }

  Entry DivByConst(const PrimExpr& lhs, int64_t val, bool round_down) {
    Entry a = Dispatch(lhs);
    TVM_FFI_ICHECK_NE(val, 0);
    if (a.coeff % val == 0) {
      if (a.base == 0) {
        // a c x  / c -> a x
        return Entry(std::abs(a.coeff / val), 0);
      }
      // positive division have a clear rounding mode.
      // Only handle case where we clearly know we need to round down.
      if (a.base > 0 && val > 0 && (round_down || parent_->CanProveGreaterEqual(lhs, 0))) {
        return Entry(a.coeff / val, a.base / val);
      }
    }
    return Everything();
  }

  Entry Dispatch_(const prim::DivObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const() && b.base != 0 && b.base != std::numeric_limits<int64_t>::min()) {
      return DivByConst(op->a, b.base, false);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::FloorDivObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const() && b.base != 0 && b.base != std::numeric_limits<int64_t>::min()) {
      return DivByConst(op->a, b.base, true);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::MinObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    return Union(a, b);
  }

  Entry Dispatch_(const prim::MaxObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    return Union(a, b);
  }

  Entry Dispatch_(const prim::SelectObj* op) final {
    Entry a = Dispatch(op->true_value);
    Entry b = Dispatch(op->false_value);
    return Union(a, b);
  }

  Entry Dispatch_(const CallObj* op) final {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3) {
      PrimExpr cond = op->args[0].as_or_throw<PrimExpr>();
      PrimExpr true_val = op->args[1].as_or_throw<PrimExpr>();
      PrimExpr false_val = op->args[2].as_or_throw<PrimExpr>();
      if (prim::IsOne(cond)) return Dispatch(true_val);
      if (prim::IsZero(cond)) return Dispatch(false_val);
      Entry a = Dispatch(true_val);
      Entry b = Dispatch(false_val);
      return Union(a, b);
    }
    return DispatchDefault_(op);
  }

  Entry ModByConst(const PrimExpr& lhs, int64_t val, bool round_down) {
    Entry a = Dispatch(lhs);
    TVM_FFI_ICHECK_NE(val, 0);
    int64_t coeff = std::gcd(a.coeff, val);
    if (a.base % coeff == 0 ||
        (a.base > 0 && (round_down || parent_->CanProveGreaterEqual(lhs, 0)))) {
      return Entry(coeff, a.base % coeff);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::FloorModObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const() && b.base != 0 && b.base != std::numeric_limits<int64_t>::min()) {
      return ModByConst(op->a, b.base, true);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::ModObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const() && b.base != 0 && b.base != std::numeric_limits<int64_t>::min()) {
      return ModByConst(op->a, b.base, false);
    }
    return Everything();
  }

  Entry Dispatch_(const VarObj* op) final {
    Var v = ffi::GetRef<Var>(op);
    auto persistent = var_map_.find(v);
    Entry result = persistent != var_map_.end() ? persistent->second : Everything();
    const auto& facts = detail::TempConstraintScope::Query(parent_);
    for (auto it = facts.rbegin(); it != facts.rend(); ++it) {
      if (const auto* binding = it->as<BindingConstraintObj>();
          binding && binding->var.same_as(v)) {
        PrimExpr value = binding->value;
        result = Dispatch(value);
        break;
      }
    }
    // Intersect temporary facts into the query result, leaving retained residues
    // unchanged when the enclosing branch scope exits.
    for (const Constraint& fact : detail::TempConstraintScope::Query(parent_)) {
      const auto* condition = fact.as<PredicateConstraintObj>();
      if (!condition) continue;
      const PrimExpr& predicate = condition->condition;
      if (auto fact = DetectPredicate(predicate); fact && fact->first.same_as(v)) {
        result = Intersect(result, fact->second);
      }
    }
    return result;
  }

  Entry Dispatch_(const prim::LShiftObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    if (b.is_const() && b.base >= 0 && b.base < 63) {
      if (dtype.MatchesCode(DLDataTypeCode::kDLUInt) && !AllowUIntAsIndex::Enabled()) {
        if (b.base >= dtype.bits()) {
          return Everything();
        }
        int pow2_shift = std::min(
            64, std::countr_zero(static_cast<uint64_t>(a.coeff)) + static_cast<int>(b.base));
        uint64_t base_u = static_cast<uint64_t>(a.base) << static_cast<unsigned>(b.base);
        return WrapUIntEntry(dtype, pow2_shift, base_u);
      }
      if (a.coeff > (std::numeric_limits<int64_t>::max() >> b.base) ||
          a.base > (std::numeric_limits<int64_t>::max() >> b.base) ||
          a.base < (std::numeric_limits<int64_t>::min() >> b.base)) {
        return Everything();
      }
      return Entry(a.coeff << b.base, a.base << b.base);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::RShiftObj* op) final {
    Entry b = Dispatch(op->b);
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    // a c x  / c -> a x
    if (b.is_const() && b.base >= 0 && b.base < dtype.bits() && b.base < 63) {
      return DivByConst(op->a, static_cast<int64_t>(1) << b.base, true);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::BitwiseAndObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const() && b.base >= 0 && b.base < std::numeric_limits<int64_t>::max()) {
      int shift;
      if (IsPowerOfTwoInt(IntImm::Int64(b.base + 1), &shift)) {
        return ModByConst(op->a, static_cast<int64_t>(1) << shift, true);
      }
    }
    return Everything();
  }

  void Reset() { var_map_.clear(); }
  void CopyFrom(const Impl& other) { var_map_ = other.var_map_; }

 private:
  /*! \brief pointer to parent. */
  AnalyzerObj* parent_{nullptr};
  // internal variable map
  std::unordered_map<Var, Entry> var_map_;
  /*!
   * \brief Refine var by intersecting entry with var's current set.
   * \param var The variable.
   * \param entry The entry to be updated.
   */
  void UpdateByIntersect(const Var& var, Entry entry) {
    Entry old = Everything();
    auto it = var_map_.find(var);
    if (it != var_map_.end()) {
      old = it->second;
    }
    var_map_[var] = Intersect(old, entry);
  }
  /*!
   * \brief Create union of two sets.
   * \param a The left operand.
   * \param b the right operand.
   */
  static Entry Union(Entry a, Entry b) {
    // {ax + y} \cup {bz + h} => {gcd(a, b) x + {y or h}}
    int64_t coeff = std::gcd(a.coeff, b.coeff);
    if (coeff == 0) {
      if (a.base == b.base) return a;
      return Everything();
    }
    int64_t base0 = a.base % coeff;
    int64_t base1 = b.base % coeff;
    if (base0 == base1) {
      return Entry(coeff, base0);
    } else {
      return Entry(std::gcd(std::gcd(base0, base1), coeff), base0);
    }
  }

  /*!
   * \brief Create interect of two sets.
   * \param a The left operand.
   * \param b the right operand.
   */
  static Entry Intersect(Entry a, Entry b) {
    // A repeated equality may refine an already constant variable. Avoid the
    // zero gcd in the general congruence formula for two singleton sets.
    if (a.is_const() && b.is_const()) return a.base == b.base ? a : Everything();
    int64_t x, y;
    int64_t c1 = a.coeff, b1 = a.base, c2 = b.coeff, b2 = b.base;
    // z = c1 * p + b1
    // z = c2 * q + b2
    // c1 * x + c2 * y = gcd(c1, c2)
    // -> c1 * p - c2 * q = b2 - b1
    // -> p = (b2 - b1) / gcd * x
    // -> q = (b2 - b1) / gcd * (-y)
    // -> z = LCM(x, y) * k + (c1 * p + b1)
    int64_t gcd = ExtendedEuclidean(c1, c2, &x, &y);
    int64_t v = b2 - b1;
    if (v % gcd == 0) {
      x = v / gcd * x;
      y = v / gcd * (-y);
      int64_t coeff = c1 / gcd * c2;
      return Entry(coeff, x * c1 + b1);
    } else {
      return Nothing();
    }
  }
  /*!
   * \brief return everything dtype can represent.
   * \return Bound that represent everything dtype can represent.
   */
  static Entry Everything() { return Entry(1, 0); }
  /*!
   * \brief return an empty set
   * \return Bound that represent everything dtype can represent.
   */
  static Entry Nothing() { return Entry(0, 1); }
};

ModularSet ModularSetAnalyzer::operator()(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->owner());
  Entry ret = impl_->Dispatch(expr);
  return ModularSet(ret.coeff, ret.base);
}

void ModularSetAnalyzer::IngestBinding(const Var& var, const PrimExpr& expr) {
  impl_->SetBinding(var, (*this)(expr), true);
}

void ModularSetAnalyzer::IngestPredicate(const PrimExpr& constraint) {
  impl_->AddPredicate(constraint);
}

ModularSetAnalyzer::ModularSetAnalyzer(AnalyzerObj* parent)
    : impl_(std::make_unique<Impl>(parent)) {}

ModularSetAnalyzer::~ModularSetAnalyzer() = default;

void ModularSetAnalyzer::Reset() {
  // Binding residues and predicate intersections must be cleared together.
  impl_->Reset();
}

void ModularSetAnalyzer::CopyFrom(const ModularSetAnalyzer& other) {
  impl_->CopyFrom(*other.impl_);
}

}  // namespace sym
}  // namespace tvm
