import casadi as cs
import numpy as np
import pytest

from casuno.nlp import Nlp  # replace with actual module import


def _make_x(n: int = 2) -> cs.MX:
    return cs.MX.sym("x", n, 1)


def test_valid_nlp_with_constraints():
    x = _make_x(2)
    f = cs.sumsqr(x)
    g = cs.vertcat(x[0] + x[1] - 1.0)
    nlp = Nlp(
        x=x,
        x_lb=cs.DM([-10.0, -10.0]),
        x_ub=cs.DM([10.0, 10.0]),
        f=f,
        g=g,
        g_lb=cs.DM([0.0]),
        g_ub=cs.DM([0.0]),
    )
    assert nlp.f.shape == (1, 1)
    assert nlp.g is not None


def test_defaults_zero_objective_and_unconstrained():
    x = _make_x(2)
    nlp = Nlp(x=x)

    assert nlp.f.shape == (1, 1)
    assert cs.evalf(nlp.f) == 0.0
    assert nlp.g is None
    assert nlp.g_lb is None
    assert nlp.g_ub is None
    assert nlp.x_lb.shape == (2, 1)
    assert nlp.x_ub.shape == (2, 1)
    assert np.all(np.isneginf(nlp.x_lb.full()))
    assert np.all(np.isposinf(nlp.x_ub.full()))


def test_rejects_non_symbolic_x():
    x_const = cs.MX.zeros(2, 1)
    with pytest.raises(ValueError, match="pure symbolic"):
        Nlp(x=x_const)


def test_rejects_non_dm_bounds():
    x = _make_x(2)
    with pytest.raises(TypeError, match="x_lb must be a DM"):
        Nlp(x=x, x_lb=[-1.0, -1.0])  # type: ignore[arg-type]


def test_rejects_non_mx_objective():
    x = _make_x(2)
    with pytest.raises(TypeError, match="f must be a MX"):
        Nlp(x=x, f=cs.DM(0))  # type: ignore[arg-type]


def test_rejects_non_scalar_objective():
    x = _make_x(2)
    with pytest.raises(ValueError, match="Objective must be a scalar"):
        Nlp(x=x, f=x)


def test_rejects_undeclared_symbols_in_f_and_g():
    x = _make_x(2)
    p = cs.MX.sym("p", 1, 1)

    with pytest.raises(ValueError, match="f is not constructed using x alone"):
        Nlp(x=x, f=x[0] + p)

    with pytest.raises(ValueError, match="g is not constructed using x alone"):
        Nlp(x=x, g=p, g_lb=cs.DM([0.0]), g_ub=cs.DM([0.0]))


def test_shape_mismatches():
    x = _make_x(2)
    with pytest.raises(ValueError, match="Decision vector dimension"):
        Nlp(x=x, x_lb=cs.DM([0.0]), x_ub=cs.DM([1.0, 1.0]))

    g = cs.vertcat(x[0])
    with pytest.raises(ValueError, match="Constraint vector g dimension"):
        Nlp(x=x, g=g, g_lb=cs.DM([0.0, 0.0]), g_ub=cs.DM([1.0, 1.0]))


def test_inverted_bounds_single_entry():
    x = _make_x(2)
    # Only the second component is inverted; catches naive .is_one() checks
    with pytest.raises(ValueError, match="x_lb must be lower than x_ub"):
        Nlp(x=x, x_lb=cs.DM([-1.0, 5.0]), x_ub=cs.DM([1.0, 2.0]))


def test_g_none_with_bounds_should_not_silently_discard():
    x = _make_x(2)
    # Currently Nlp.set_defaults() overwrites g_lb/g_ub to None instead of raising
    nlp = Nlp(x=x, g=None, g_lb=cs.DM([0.0]), g_ub=cs.DM([1.0]))
    assert nlp.g_lb is None
