# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.


from typing import ClassVar

import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.sym import ConstIntBound

NEG_INF = ConstIntBound.NEG_INF
POS_INF = ConstIntBound.POS_INF


class TestCase:
    __test__ = False

    def __init__(self, expr, expected_bounds, known_bounds=None, constraint=None):
        self.expr = expr
        self.expected_bounds = expected_bounds
        if known_bounds is None:
            self.known_bounds = {}
        else:
            self.known_bounds = known_bounds

        self.constraint = constraint

    @property
    def __name__(self):
        return str(self.expr)


class BaseCompare:
    def test_const_bounds(self, test_case):
        analyzer = tvm_tirx.sym.Analyzer()
        analyzer_context = tvm_tirx.sym.ConstraintContext()

        for var, bounds in test_case.known_bounds.items():
            if bounds[0] != tvm_tirx.sym.ConstIntBound.NEG_INF:
                analyzer_context.append(tvm_tirx.sym.PredicateConstraint(var >= bounds[0]))
            if bounds[1] != tvm_tirx.sym.ConstIntBound.POS_INF:
                analyzer_context.append(tvm_tirx.sym.PredicateConstraint(var <= bounds[1]))
            analyzer.sync_constraint_context(analyzer_context)
            if bounds != (NEG_INF, POS_INF):
                assert analyzer.const_int_bound_is_bound(var)

        if test_case.constraint is not None:
            analyzer_context.append(tvm_tirx.sym.PredicateConstraint(test_case.constraint))
            analyzer.sync_constraint_context(analyzer_context)

        bounds = analyzer.const_int_bound(test_case.expr)

        if test_case.expected_bounds[0] is None:
            assert bounds.max_value == test_case.expected_bounds[1]
        elif test_case.expected_bounds[1] is None:
            assert bounds.min_value == test_case.expected_bounds[0]
        else:
            assert (bounds.min_value, bounds.max_value) == test_case.expected_bounds


class TestDataType(BaseCompare):
    @pytest.fixture(
        params=[
            TestCase(tvm_tirx.tirx.Var("x", "int64"), (NEG_INF, POS_INF)),
            TestCase(tvm_tirx.tirx.Var("x", "int8"), (-128, 127)),
            TestCase(tvm_tirx.tirx.Var("x", "uint8"), (0, 255)),
            TestCase(tvm_tirx.tirx.Var("x", "int32"), (-(2**31), 2**31 - 1)),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


def test_plain_var_non_negative_bound_requires_context():
    var = tvm_tirx.tirx.Var("x", "int64")
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()

    assert analyzer.const_int_bound(var).min_value == NEG_INF
    parent_context_1 = analyzer_context
    analyzer_context = analyzer_context.snapshot()
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(var >= 0))
    analyzer.sync_constraint_context(analyzer_context)
    try:
        assert analyzer.const_int_bound(var).min_value == 0
    finally:
        analyzer_context = parent_context_1
        analyzer.sync_constraint_context(analyzer_context)
    assert analyzer.const_int_bound(var).min_value == NEG_INF


def test_affine_predicate_bound():
    x = tvm_tirx.tirx.Var("x", "int64")
    analyzer = tvm_tirx.sym.Analyzer()
    parent = tvm_tirx.sym.ConstraintContext()
    context = parent.snapshot()
    context.append(tvm_tirx.sym.PredicateConstraint(3 * x + 2 == -7))
    analyzer.sync_constraint_context(context)
    bound = analyzer.const_int_bound(x)
    assert (bound.min_value, bound.max_value) == (-3, -3)
    analyzer.sync_constraint_context(parent)
    bound = analyzer.const_int_bound(x)
    assert (bound.min_value, bound.max_value) == (NEG_INF, POS_INF)


class TestCastBound(BaseCompare):
    x = tvm_tirx.tirx.Var("x", "int8")
    tmod = tvm_tirx.tirx.truncmod

    @pytest.fixture(
        params=[
            # truncmod(int8(-1), 3) == -1 wraps to 2**32 - 1 when cast to uint32.
            TestCase(tmod(x, 3).astype("uint32"), (0, 2**32 - 1)),
            TestCase((tmod(x, 3) + 2).astype("uint32"), (0, 4)),
            TestCase(tmod(x, 3).astype("float32").astype("int32"), (-2, 2)),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


def test_unsigned_sub_underflow_requires_index_mode():
    x = tvm_tirx.tirx.Var("x", "uint32")
    expr = x % 7 - 6
    analyzer = tvm_tirx.sym.Analyzer()

    bound = analyzer.const_int_bound(expr)
    assert (bound.min_value, bound.max_value) == (0, 2**32 - 1)
    with tvm_tirx.sym.allow_uint_as_index():
        bound = analyzer.const_int_bound(expr)
        assert (bound.min_value, bound.max_value) == (-6, 0)
    bound = analyzer.const_int_bound(expr)
    assert (bound.min_value, bound.max_value) == (0, 2**32 - 1)


class TestAddSubBound(BaseCompare):
    x = tvm_tirx.tirx.Var("x", "int64")
    y = tvm_tirx.tirx.Var("y", "int64")

    @pytest.fixture(
        params=[
            TestCase(x + y, (NEG_INF, POS_INF)),
            TestCase(x + y, (1, 14), known_bounds={x: (0, 4), y: (1, 10)}),
            TestCase(x - y, (-10, 3), known_bounds={x: (0, 4), y: (1, 10)}),
            TestCase(x - y, (-10, POS_INF), known_bounds={x: (0, POS_INF), y: (1, 10)}),
            TestCase(1 - x, (NEG_INF, 1), known_bounds={x: (0, POS_INF), y: (1, 10)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


@pytest.mark.xfail(reason="Not currently supported")
class TestBoundsUsingReciprocals(BaseCompare):
    """Special handling for differences of reciprocals

    These terms can appear when comparing the number of operations for
    different orderings of matrix multiplications, with A, B, and C
    known to be positive values.

    In these cases, comparing `(A+B)*C < A*B` is equivalent to
    `1/A + 1/B < 1/C`.  Working in terms of the reciprocals
    allows the ConstIntBound analyzer to provide a tighter
    bound for these differences than would otherwise be
    available.

    For `(A+B)*C - A*B`, the normal bottom-up integer bounds are unable to
    provide the bounds required to provide these inequalities, because they
    treat the terms as uncorrelated.  That is, they assume that `(A+B)*C` may
    achieve its minimum while `A*B` simultaneously achieves its maximum.
    """

    A, B, C = (tvm_tirx.tirx.Var(letter, "int64") for letter in "ABC")

    symmetric_bounds: ClassVar[dict] = {A: (1, 4095), B: (1, 4095), C: (2048, 2048)}
    asymmetric_bounds: ClassVar[dict] = {A: (1, 1024), B: (1, POS_INF), C: (2048, 2048)}

    _test_case_params = (
        TestCase((A + B) * C - A * B, (2048, None), known_bounds=symmetric_bounds),
        TestCase((A + B) * C - B * A, (2048, None), known_bounds=symmetric_bounds),
        TestCase(A * B - (A + B) * C, (None, -2048), known_bounds=symmetric_bounds),
        TestCase(B * A - (A + B) * C, (None, -2048), known_bounds=symmetric_bounds),
        TestCase((A + B) * C - A * B, (2048, None), known_bounds=asymmetric_bounds),
        TestCase((A + B) * C - B * A, (2048, None), known_bounds=asymmetric_bounds),
        TestCase(A * B - (A + B) * C, (None, -2048), known_bounds=asymmetric_bounds),
        TestCase(B * A - (A + B) * C, (None, -2048), known_bounds=asymmetric_bounds),
    )

    @pytest.fixture(params=_test_case_params, scope="session")
    def test_case(self, request):
        return request.param


class TestMulBound(BaseCompare):
    # Keep the infinity cases unbounded by a narrower variable type.
    x, y = tvm_tirx.tirx.Var("x", "int64"), tvm_tirx.tirx.Var("y", "int64")

    @pytest.fixture(
        params=[
            TestCase(x * y + 20, (0, 60), {x: (-2, 4), y: (4, 10)}),
            TestCase(x * y, (-32, 24), {x: (-3, 4), y: (-8, 2)}),
            TestCase(x * y, (NEG_INF, POS_INF), {x: (NEG_INF, 4), y: (-8, 2)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestTruncDivBound(BaseCompare):
    # Keep the infinity cases unbounded by a narrower variable type.
    x, y = tvm_tirx.tirx.Var("x", "int64"), tvm_tirx.tirx.Var("y", "int64")

    expr = tvm_tirx.tirx.truncdiv(x, y)

    @pytest.fixture(
        params=[
            TestCase(expr, (-2, None), {x: (-9, 4), y: (4, 10)}),
            TestCase(expr, (-4, 9), {x: (-9, 4), y: (-2, 0)}),
            TestCase(expr, (NEG_INF, POS_INF), {x: (NEG_INF, 4), y: (-2, 1)}),
            TestCase(expr, (-9, 9), {x: (-9, 4), y: (-4, 12)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestTruncModBound(BaseCompare):
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")

    expr = tvm_tirx.tirx.truncmod(x, y)

    @pytest.fixture(
        params=[
            TestCase(expr, (-9, 4), {x: (-9, 4), y: (4, 10)}),
            TestCase(expr, (-9, 9), {x: (NEG_INF, POS_INF), y: (4, 10)}),
            TestCase(expr, (0, 9), {x: (1, POS_INF), y: (4, 10)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestFloorDivBound(BaseCompare):
    # Keep the infinity cases unbounded by a narrower variable type.
    x, y = tvm_tirx.tirx.Var("x", "int64"), tvm_tirx.tirx.Var("y", "int64")
    ux = tvm_tirx.tirx.Var("x", "uint32")
    uy = tvm_tirx.tirx.Var("y", "uint32")

    @pytest.fixture(
        params=[
            TestCase(x // y, (-9 // 4, None), {x: (-9, 4), y: (4, 10)}),
            TestCase(x // y, (-4, 9), {x: (-9, 4), y: (-2, 0)}),
            TestCase(x // y, (NEG_INF, POS_INF), {x: (NEG_INF, 4), y: (-2, 1)}),
            TestCase(x // y, (-9, 9), {x: (-9, 4), y: (-4, 12)}),
            TestCase(ux // uy, (0, 4), {ux: (1, 4), uy: (0, 12)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestFloorModBound(BaseCompare):
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")

    @pytest.fixture(
        params=[
            TestCase(x % y, (0, 9), {x: (-9, 4), y: (4, 10)}),
            TestCase(x % y, (0, 9), {x: (NEG_INF, POS_INF), y: (4, 10)}),
            TestCase(x % y, (0, 9), {x: (1, POS_INF), y: (4, 10)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestModBoundWithModularSet(BaseCompare):
    """floormod/truncmod bounds tightened by modular-set information.

    When the dividend satisfies `a == base (mod coeff)` and
    `g = gcd(coeff, divisor) > 1`, `floormod(a, divisor)` can only take the
    values `{r, r + g, ..., divisor - g + r}` where `r = base % g`.

    Regression test for a bug where the residue was normalized modulo the
    divisor instead of modulo `g`, yielding invalid bounds (min > max) such
    as [255, 191] for `(n * 320 + 255) % 256`. Such bounds let
    `CanProve(..., kSymbolicBound)` incorrectly validate the bounds
    predicates of imperfect loop splits, so scheduled GPU kernels silently
    lost their out-of-bounds guards.
    """

    n = tvm_tirx.tirx.Var("n", "int64")
    tmod = tvm_tirx.tirx.truncmod

    _test_case_params = (
        # gcd(320, 256) = 64, base 255 -> residue 63: values {63, 127, 191, 255}
        TestCase((n * 320 + 255) % 256, (63, 255)),
        # coeff divides the divisor, base 0: multiples of 16
        TestCase((n * 16) % 7168, (0, 7152)),
        # base already smaller than the gcd: values {3, 67, 131, 195}
        TestCase((n * 64 + 3) % 256, (3, 195)),
        # truncated mod mirrors the residues on the negative side
        TestCase(tmod(n * 64 + 3, 256), (-253, 195)),
        # non-negative dividend keeps the one-sided range
        TestCase(tmod(n * 64 + 3, 256), (3, 195), {n: (0, POS_INF)}),
        # the modular bound must not discard a tighter interval bound:
        # dividend in [63, 127] -> values {63, 127}, not [63, 255]
        TestCase((n * 64 + 63) % 256, (63, 127), {n: (0, 1)}),
        # same for truncmod with a negative dividend range: values {-67, -3}
        TestCase(tmod(n * 64 + 61, 256), (-67, -3), {n: (-2, -1)}),
        # floormod of the same negative range: values {189, 253}, the
        # modular residue set {61, 125, 189, 253} bounds it to [61, 253]
        TestCase((n * 64 + 61) % 256, (61, 253), {n: (-2, -1)}),
        # Truncated mod with an entirely-negative dividend whose magnitude is
        # below the divisor: no reduction happens, so the result equals the
        # dividend and the bound is [a.min, a.max], not the loose [a.min, 0].
        TestCase(tmod(n, 256), (-5, -3), {n: (-5, -3)}),
        # A negative dividend that spans a multiple of the divisor can still
        # reach 0, so the upper bound stays 0 (no tightening here).
        TestCase(tmod(n, 256), (-255, 0), {n: (-1000, -300)}),
    )

    @pytest.fixture(params=_test_case_params, scope="session")
    def test_case(self, request):
        return request.param


class TestMinMaxBound(BaseCompare):
    # Keep the infinity cases unbounded by a narrower variable type.
    x, y = tvm_tirx.tirx.Var("x", "int64"), tvm_tirx.tirx.Var("y", "int64")

    @pytest.fixture(
        params=[
            TestCase(tvm_tirx.tirx.min(x, y), (-9, 10), {x: (-9, 11), y: (4, 10)}),
            TestCase(tvm_tirx.tirx.min(x, y), (NEG_INF, 10), {x: (NEG_INF, POS_INF), y: (4, 10)}),
            TestCase(tvm_tirx.tirx.max(x, y), (4, POS_INF), {x: (NEG_INF, POS_INF), y: (4, 10)}),
            TestCase(tvm_tirx.tirx.max(x, y), (4, POS_INF), {x: (1, POS_INF), y: (4, 10)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestSelectBound(BaseCompare):
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")

    @pytest.fixture(
        params=[
            TestCase(
                tvm_tirx.tirx.Select(x > 1, (y < 0).astype("int32"), y + 1),
                (0, 11),
                {x: (-9, 11), y: (4, 10)},
            ),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestShiftAndBound(BaseCompare):
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")

    @pytest.fixture(
        params=[
            TestCase(x >> y, (-3, 2), {x: (-9, 11), y: (2, 10)}),
            TestCase(x & y, (0, 10), {x: (-9, 11), y: (2, 10)}),
            TestCase(x & y, (0, 10), {x: (10, 11), y: (2, 10)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestMixIndexBound(BaseCompare):
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    tdiv = tvm_tirx.tirx.truncdiv
    tmod = tvm_tirx.tirx.truncmod

    @pytest.fixture(
        params=[
            TestCase(tmod(x, 8) + tdiv(x, 8) * 8, (0, 24 - 1), {x: (0, 24 - 1), y: (0, 3 - 1)}),
            TestCase(y + x * 3, (0, 24 * 3 - 1), {x: (0, 24 - 1), y: (0, 3 - 1)}),
            TestCase(
                tmod(x, 7) + tdiv(x, 7) * 7, (0, (23 // 7) * 7 + 6), {x: (0, 24 - 1), y: (0, 3 - 1)}
            ),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestLetBound(BaseCompare):
    x = tvm_tirx.tirx.Var("x", "int32")

    @pytest.fixture(
        params=[
            TestCase(tvm_tirx.tirx.Let(x, 1, x + 1), (2, 2)),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestFloorModNegativeDivisor(BaseCompare):
    flm, fld = tvm_tirx.tirx.floormod, tvm_tirx.tirx.floordiv
    a, b = tvm_tirx.tirx.Var("a", "int32"), tvm_tirx.tirx.Var("b", "int32")

    @pytest.fixture(
        params=[
            TestCase(a % b, (-4, 6), {a: (0, 6), b: (-5, 7)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestDivModAssumeNoZeroDivisor(BaseCompare):
    """Divmod non negative expression makes assumption that divide by
    zero won't occur this assumption is important to get best result
    from symbolic shape programs
    """

    a, b = tvm_tirx.tirx.Var("a", "int32"), tvm_tirx.tirx.Var("b", "int32")

    @pytest.fixture(
        params=[
            TestCase(a // b, (0, 6), {a: (0, 6), b: (0, POS_INF)}),
            TestCase(a % b, (0, 6), {a: (0, 6), b: (0, POS_INF)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestMultipleCondition(BaseCompare):
    a = tvm_tirx.tirx.Var("a", "int32")

    @pytest.fixture(
        params=[
            TestCase(
                a % 58 - 1,
                (0, None),
                known_bounds={a: (0, 128)},
                constraint=tvm_tirx.tirx.all(1 <= a % 58, a % 58 < 57),
            ),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestBroadcastBound(BaseCompare):
    a = tvm_tirx.tirx.Var("a", "int32")

    @pytest.fixture(
        params=[
            TestCase(tvm_tirx.ir.prim.vector_expr.Broadcast(a, 4), (0, 128), {a: (0, 128)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestRampBound(BaseCompare):
    a = tvm_tirx.tirx.Var("a", "int32")

    @pytest.fixture(
        params=[
            TestCase(
                tvm_tirx.ir.prim.vector_expr.Ramp(a, 2, 4) + 2, (2, 128 + 2 * 3 + 2), {a: (0, 128)}
            ),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


class TestModularSetBound(BaseCompare):
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    tx = tvm_tirx.tirx.Var("tx", "int32")
    bx = tvm_tirx.tirx.Var("bx", "int32")

    expr = (bx * 2048 + tx * 16) % 7168

    @pytest.fixture(
        params=[
            TestCase(expr, (0, 7152), {bx: (0, 3584), tx: (0, 128)}),
        ],
        scope="session",
    )
    def test_case(self, request):
        return request.param


def test_zero_divisor_returns_unbounded_instead_of_crashing():
    analyzer = tvm_tirx.sym.Analyzer()
    ctx = tvm_tirx.sym.ConstraintContext()
    a = tvm_tirx.tirx.Var("a", "int32")
    b = tvm_tirx.tirx.Var("b", "int32")
    ctx.append(tvm_tirx.sym.PredicateConstraint(b == 0))
    analyzer.sync_constraint_context(ctx)
    for expr in [
        tvm_tirx.tirx.floordiv(a, b),
        tvm_tirx.tirx.floormod(a, b),
        tvm_tirx.tirx.truncdiv(a, b),
        tvm_tirx.tirx.truncmod(a, b),
    ]:
        bound = analyzer.const_int_bound(expr)
        assert bound.min_value == -(1 << 31)
        assert bound.max_value == (1 << 31) - 1


def test_bitwise_or_and_xor_bounds():
    analyzer = tvm_tirx.sym.Analyzer()
    ctx = tvm_tirx.sym.ConstraintContext()
    a = tvm_tirx.tirx.Var("a", "int32")
    b = tvm_tirx.tirx.Var("b", "int32")
    ctx.append(tvm_tirx.sym.RangeConstraint(a, tvm_tirx.ir.Range(0, 8)))
    ctx.append(tvm_tirx.sym.RangeConstraint(b, tvm_tirx.ir.Range(2, 12)))
    analyzer.sync_constraint_context(ctx)
    or_bound = analyzer.const_int_bound(a | b)
    assert or_bound.min_value == 2
    assert or_bound.max_value == 15
    xor_bound = analyzer.const_int_bound(a ^ b)
    assert xor_bound.min_value == 0
    assert xor_bound.max_value == 15


def test_contradictory_divisor_bounds_do_not_crash():
    analyzer = tvm_tirx.sym.Analyzer()
    ctx = tvm_tirx.sym.ConstraintContext()
    a = tvm_tirx.tirx.Var("a", "int32")
    n = tvm_tirx.tirx.Var("n", "int32")
    ctx.append(tvm_tirx.sym.PredicateConstraint(n >= 0))
    ctx.append(tvm_tirx.sym.PredicateConstraint(n <= -1))
    analyzer.sync_constraint_context(ctx)
    for expr in [
        tvm_tirx.tirx.floordiv(a, n),
        tvm_tirx.tirx.floormod(a, n),
        tvm_tirx.tirx.truncdiv(a, n),
        tvm_tirx.tirx.truncmod(a, n),
    ]:
        bound = analyzer.const_int_bound(expr)
        assert bound.min_value == -(1 << 31)
        assert bound.max_value == (1 << 31) - 1


def test_if_then_else_bounds():
    analyzer = tvm_tirx.sym.Analyzer()
    n = tvm_tirx.tirx.Var("n", "int32")
    x = tvm_tirx.tirx.Var("x", "int32")

    ext = tvm_tirx.tirx.if_then_else(
        0 < n, tvm_tirx.tirx.floordiv(tvm_tirx.tirx.min(n, 24) - 1, 16) * 16 + 16, 0
    )
    bound = analyzer.const_int_bound(ext)
    assert (bound.min_value, bound.max_value) == (0, 32)

    pos_only = tvm_tirx.tirx.if_then_else(x > 0, x, 0)
    bound_pos = analyzer.const_int_bound(pos_only)
    assert (bound_pos.min_value, bound_pos.max_value) == (0, (1 << 31) - 1)

    # Nested and shared-variable branches must not trigger memoization conflicts.
    nested = tvm_tirx.tirx.if_then_else(
        x > 0, tvm_tirx.tirx.if_then_else(x < 5, x + 1, x - 1), x - 1
    )
    bound_nested = analyzer.const_int_bound(nested)
    assert (bound_nested.min_value, bound_nested.max_value) == (-(1 << 31) - 1, (1 << 31) - 2)

    # Unreachable branch under outer constraint must not widen.
    ctx = tvm_tirx.sym.ConstraintContext()
    ctx.append(tvm_tirx.sym.PredicateConstraint(x >= 0))
    ctx.append(tvm_tirx.sym.PredicateConstraint(x <= 10))
    analyzer.sync_constraint_context(ctx)
    pruned = analyzer.const_int_bound(tvm_tirx.tirx.if_then_else(x > 20, 100, x))
    assert (pruned.min_value, pruned.max_value) == (0, 10)

    # Unreachable false branch and folded multi-var conditions must also prune.
    ctx_false = tvm_tirx.sym.ConstraintContext()
    ctx_false.append(tvm_tirx.sym.PredicateConstraint(n >= 1))
    ctx_false.append(tvm_tirx.sym.PredicateConstraint(n <= 16))
    analyzer.sync_constraint_context(ctx_false)
    pruned_false = analyzer.const_int_bound(tvm_tirx.tirx.if_then_else(0 < n, n, 1000))
    assert (pruned_false.min_value, pruned_false.max_value) == (1, 16)

    i = tvm_tirx.tirx.Var("i", "int32")
    ctx_range = tvm_tirx.sym.ConstraintContext()
    ctx_range.append(tvm_tirx.sym.RangeConstraint(i, tvm_tirx.ir.Range(1, 17)))
    analyzer.sync_constraint_context(ctx_range)
    pruned_range = analyzer.const_int_bound(tvm_tirx.tirx.if_then_else(i > 0, i, 1000))
    assert (pruned_range.min_value, pruned_range.max_value) == (1, 16)

    x2 = tvm_tirx.tirx.Var("x2", "int32")
    y2 = tvm_tirx.tirx.Var("y2", "int32")
    ctx_multi = tvm_tirx.sym.ConstraintContext()
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(x2 >= 0))
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(x2 <= 5))
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(y2 >= 0))
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(y2 <= 5))
    analyzer.sync_constraint_context(ctx_multi)
    pruned_le = analyzer.const_int_bound(tvm_tirx.tirx.if_then_else(x2 <= 10, x2 * 2, -999))
    assert (pruned_le.min_value, pruned_le.max_value) == (0, 10)
    pruned_sum = analyzer.const_int_bound(tvm_tirx.tirx.if_then_else(x2 + y2 > 20, 999, x2))
    assert (pruned_sum.min_value, pruned_sum.max_value) == (0, 5)

    # Outer TempConstraintScope premise must prune unreachable inner false branch.
    ctx_wide = tvm_tirx.sym.ConstraintContext()
    ctx_wide.append(tvm_tirx.sym.PredicateConstraint(n >= -5))
    ctx_wide.append(tvm_tirx.sym.PredicateConstraint(n <= 16))
    analyzer.sync_constraint_context(ctx_wide)
    nested_pruned = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(n >= 1, tvm_tirx.tirx.if_then_else(0 < n, n, 1000), 0)
    )
    assert (nested_pruned.min_value, nested_pruned.max_value) == (0, 16)

    # Soundness: narrowing/sign-changing Cast and unsigned wrapping arithmetic
    # in if_then_else predicates must not falsely prune reachable branches.
    ctx_cast = tvm_tirx.sym.ConstraintContext()
    ctx_cast.append(tvm_tirx.sym.PredicateConstraint(x >= -5))
    ctx_cast.append(tvm_tirx.sym.PredicateConstraint(x <= 5))
    analyzer.sync_constraint_context(ctx_cast)
    # Probe 2: Cast("int32", Cast("uint8", x)) >= 200 is reachable for x == -1.
    b_probe2 = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("int32", tvm_tirx.tirx.Cast("uint8", x)) >= 200, 100, -100
        )
    )
    assert (b_probe2.min_value, b_probe2.max_value) == (-100, 100)

    u32 = tvm_tirx.tirx.Var("u32", "uint32")
    ctx_u32 = tvm_tirx.sym.ConstraintContext()
    ctx_u32.append(tvm_tirx.sym.PredicateConstraint(u32 >= tvm_tirx.ir.IntImm("uint32", 4294967196)))
    ctx_u32.append(tvm_tirx.sym.PredicateConstraint(u32 <= tvm_tirx.ir.IntImm("uint32", 4294967295)))
    analyzer.sync_constraint_context(ctx_u32)
    # Probe 4a: uint32 addition wraparound + Cast("int64", ...) < 100 is reachable.
    b_probe4a = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("int64", u32 + tvm_tirx.ir.IntImm("uint32", 50))
            < tvm_tirx.ir.IntImm("int64", 100),
            100,
            -100,
        )
    )
    assert (b_probe4a.min_value, b_probe4a.max_value) == (-100, 100)

    # REPRO 1 & Hit #301: Cast("int32", uint32) and bitwise ops under uint32 bounds.
    ctx_u32_max = tvm_tirx.sym.ConstraintContext()
    ctx_u32_max.append(
        tvm_tirx.sym.PredicateConstraint(u32 == tvm_tirx.ir.IntImm("uint32", 0xFFFFFFFF))
    )
    analyzer.sync_constraint_context(ctx_u32_max)
    b_repro1 = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(tvm_tirx.tirx.Cast("int32", u32) < 0, 100, -100)
    )
    assert b_repro1.max_value == 100

    ctx_u32_301 = tvm_tirx.sym.ConstraintContext()
    ctx_u32_301.append(
        tvm_tirx.sym.PredicateConstraint(u32 >= tvm_tirx.ir.IntImm("uint32", 4294967286))
    )
    ctx_u32_301.append(
        tvm_tirx.sym.PredicateConstraint(u32 <= tvm_tirx.ir.IntImm("uint32", 4294967291))
    )
    analyzer.sync_constraint_context(ctx_u32_301)
    b_hit301 = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(
            -1 <= (tvm_tirx.tirx.truncdiv(tvm_tirx.tirx.Cast("int32", u32), 2) & -1), 100, -100
        )
    )
    assert (b_hit301.min_value, b_hit301.max_value) == (-100, 100)

    # Unsigned bitwise / wraparound in const_int_bound(if_then_else(...))
    v1_u8 = tvm_tirx.tirx.Var("v1_u8", "uint8")
    ctx_u8 = tvm_tirx.sym.ConstraintContext()
    ctx_u8.append(tvm_tirx.sym.PredicateConstraint(v1_u8 >= tvm_tirx.ir.IntImm("uint8", 1)))
    ctx_u8.append(tvm_tirx.sym.PredicateConstraint(v1_u8 <= tvm_tirx.ir.IntImm("uint8", 247)))
    analyzer.sync_constraint_context(ctx_u8)
    b_1602 = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(v1_u8 > (v1_u8 | tvm_tirx.ir.IntImm("uint8", 150)), 100, -100)
    )
    assert b_1602.min_value == -100
    b_542 = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(
            v1_u8 > (tvm_tirx.ir.IntImm("uint8", 2) - tvm_tirx.ir.IntImm("uint8", 50)), 100, -100
        )
    )
    assert b_542.min_value == -100

    # Inner zero-divisor floormod inside outer floormod must not crash ModularSet.
    z = tvm_tirx.tirx.Var("z", "int32")
    ctx_zero = tvm_tirx.sym.ConstraintContext()
    ctx_zero.append(tvm_tirx.sym.PredicateConstraint(z == 0))
    analyzer.sync_constraint_context(ctx_zero)
    b_inner_zero = analyzer.const_int_bound(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.floormod(tvm_tirx.tirx.floormod(x, z), 2) == 0, 100, -100
        )
    )
    assert (b_inner_zero.min_value, b_inner_zero.max_value) == (-100, 100)


def test_cast_uint_wraparound_and_binding_let_soundness():
    an = tvm_tirx.sym.Analyzer()
    u32 = tvm_tirx.tirx.Var("u32", "uint32")
    u64 = tvm_tirx.tirx.Var("u64", "uint64")
    u8 = tvm_tirx.tirx.Var("u8", "uint8")
    x = tvm_tirx.tirx.Var("x", "int32")

    # Partial-overlap Cast must not clamp out-of-range values.
    assert not an.can_prove(tvm_tirx.tirx.Cast("int32", u32) >= 0)
    assert not an.can_prove(
        tvm_tirx.tirx.Cast("int32", u32) >= 0, tvm_tirx.sym.ProofStrength.SYMBOLIC_BOUND
    )
    assert not an.can_prove(
        tvm_tirx.tirx.Cast("int64", u64) >= tvm_tirx.ir.IntImm("int64", 0)
    )
    assert not an.can_prove(
        u8 >= tvm_tirx.ir.IntImm("uint8", 10), tvm_tirx.sym.ProofStrength.SYMBOLIC_BOUND
    )
    b_i8_from_u8 = an.const_int_bound(tvm_tirx.tirx.Cast("int8", u8))
    assert (b_i8_from_u8.min_value, b_i8_from_u8.max_value) == (-128, 127)

    an_i = tvm_tirx.sym.Analyzer()
    ctx_i = tvm_tirx.sym.ConstraintContext()
    ctx_i.append(tvm_tirx.sym.PredicateConstraint(x >= 0))
    ctx_i.append(tvm_tirx.sym.PredicateConstraint(x <= 200))
    an_i.sync_constraint_context(ctx_i)
    b_i8_from_i32 = an_i.const_int_bound(tvm_tirx.tirx.Cast("int8", x))
    assert (b_i8_from_i32.min_value, b_i8_from_i32.max_value) == (-128, 127)

    # Let and BindingConstraint must not bypass HasPotentiallyNonMonotoneOp in eval_branch.
    b_let_cast = an.const_int_bound(
        tvm_tirx.tirx.Let(
            x,
            tvm_tirx.tirx.Cast("int32", u32),
            tvm_tirx.tirx.if_then_else(x < 0, 100, -100),
        )
    )
    assert (b_let_cast.min_value, b_let_cast.max_value) == (-100, 100)

    an_bc = tvm_tirx.sym.Analyzer()
    ctx_bc = tvm_tirx.sym.ConstraintContext()
    ctx_bc.append(tvm_tirx.sym.BindingConstraint(x, tvm_tirx.tirx.Cast("int32", u32)))
    an_bc.sync_constraint_context(ctx_bc)
    assert not an_bc.can_prove(x >= 0)
    b_bc_cast = an_bc.const_int_bound(tvm_tirx.tirx.if_then_else(x < 0, 100, -100))
    assert (b_bc_cast.min_value, b_bc_cast.max_value) == (-100, 100)

    # Unsigned Add/Mul/LShift wraparound in ConstIntBound + Let/BindingConstraint bypass.
    y = tvm_tirx.tirx.Var("y", "uint8")
    z = tvm_tirx.tirx.Var("z", "uint8")
    w = tvm_tirx.tirx.Var("w", "uint8")
    an_u8 = tvm_tirx.sym.Analyzer()
    ctx_u8 = tvm_tirx.sym.ConstraintContext()
    ctx_u8.append(tvm_tirx.sym.PredicateConstraint(u8 >= tvm_tirx.ir.IntImm("uint8", 200)))
    ctx_u8.append(tvm_tirx.sym.PredicateConstraint(u8 <= tvm_tirx.ir.IntImm("uint8", 250)))
    an_u8.sync_constraint_context(ctx_u8)

    b_u8_add = an_u8.const_int_bound(u8 + tvm_tirx.ir.IntImm("uint8", 100))
    assert (b_u8_add.min_value, b_u8_add.max_value) == (0, 255)
    b_u8_mul = an_u8.const_int_bound(u8 * tvm_tirx.ir.IntImm("uint8", 3))
    assert (b_u8_mul.min_value, b_u8_mul.max_value) == (0, 255)
    b_u8_shl = an_u8.const_int_bound(u8 << tvm_tirx.ir.IntImm("uint8", 1))
    assert (b_u8_shl.min_value, b_u8_shl.max_value) == (0, 255)

    b_let_u8 = an_u8.const_int_bound(
        tvm_tirx.tirx.Let(
            y,
            u8 + tvm_tirx.ir.IntImm("uint8", 100),
            tvm_tirx.tirx.if_then_else(y < tvm_tirx.ir.IntImm("uint8", 100), 100, -100),
        )
    )
    assert (b_let_u8.min_value, b_let_u8.max_value) == (-100, 100)

    ctx_u8_bc = tvm_tirx.sym.ConstraintContext()
    ctx_u8_bc.append(tvm_tirx.sym.PredicateConstraint(u8 >= tvm_tirx.ir.IntImm("uint8", 200)))
    ctx_u8_bc.append(tvm_tirx.sym.PredicateConstraint(u8 <= tvm_tirx.ir.IntImm("uint8", 250)))
    ctx_u8_bc.append(tvm_tirx.sym.BindingConstraint(y, u8 + tvm_tirx.ir.IntImm("uint8", 100)))
    ctx_u8_bc.append(tvm_tirx.sym.BindingConstraint(z, u8 * tvm_tirx.ir.IntImm("uint8", 3)))
    ctx_u8_bc.append(tvm_tirx.sym.BindingConstraint(w, u8 << tvm_tirx.ir.IntImm("uint8", 1)))
    an_u8_bc = tvm_tirx.sym.Analyzer()
    an_u8_bc.sync_constraint_context(ctx_u8_bc)
    for var in (y, z, w):
        b_bc_u8 = an_u8_bc.const_int_bound(
            tvm_tirx.tirx.if_then_else(var < tvm_tirx.ir.IntImm("uint8", 100), 100, -100)
        )
        assert (b_bc_u8.min_value, b_bc_u8.max_value) == (-100, 100)

    # uint64 wraparound must also fall back to [0, POS_INF].
    b_u64_add = an.const_int_bound(
        tvm_tirx.ir.IntImm("uint64", 1 << 63) + tvm_tirx.ir.IntImm("uint64", 1 << 63)
    )
    assert (b_u64_add.min_value, b_u64_add.max_value) == (0, POS_INF)

    # RShift with negative or oversized shift bounds must return Everything(dtype).
    v32 = tvm_tirx.tirx.Var("v32", "int32")
    e_rshift = tvm_tirx.ir.IntImm("int32", -65) >> (v32 >> 28)
    b_rshift = an.const_int_bound(e_rshift)
    assert b_rshift.min_value <= -33
    assert (b_rshift.min_value, b_rshift.max_value) == (-(1 << 31), (1 << 31) - 1)
    assert not an.can_prove(e_rshift >= -1)
    assert not an.can_prove(tvm_tirx.tirx.EQ(e_rshift, -1))
    assert an.simplify(tvm_tirx.tirx.if_then_else(e_rshift < -1, 100, -100)) != -100

    # ModularSet -> ConstIntBound must respect uint wraparound and narrowing casts.
    b_u32_tmod = an.const_int_bound(
        tvm_tirx.tirx.truncmod(
            tvm_tirx.ir.IntImm("uint32", 7) - tvm_tirx.ir.IntImm("uint32", 9),
            tvm_tirx.ir.IntImm("uint32", 9),
        )
    )
    assert (b_u32_tmod.min_value, b_u32_tmod.max_value) == (2, 2)
    b_u8_tmod = an.const_int_bound(
        tvm_tirx.tirx.truncmod(
            tvm_tirx.tirx.Cast("uint8", tvm_tirx.ir.IntImm("int64", -1)),
            tvm_tirx.ir.IntImm("uint8", 10),
        )
    )
    assert (b_u8_tmod.min_value, b_u8_tmod.max_value) == (5, 5)
    b_u32_big = an.const_int_bound(
        tvm_tirx.tirx.truncmod(
            tvm_tirx.ir.IntImm("uint32", 6036)
            + tvm_tirx.ir.IntImm("uint32", 4294967295) * tvm_tirx.ir.IntImm("uint32", 8686),
            tvm_tirx.ir.IntImm("uint32", 2147483647),
        )
    )
    assert (b_u32_big.min_value, b_u32_big.max_value) == (2147480999, 2147480999)


if __name__ == "__main__":
    tvm_tirx.testing.main()
