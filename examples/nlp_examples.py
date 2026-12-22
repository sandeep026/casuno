import casadi as cs
import numpy as np

from casuno.nlp import Nlp


def hs071() -> tuple[Nlp, list[float]]:
    """Construct the Hock-Schittkowski #71 NLP and its standard starting point."""
    x = cs.MX.sym("x", 4, 1)
    x0, x1, x2, x3 = x[0], x[1], x[2], x[3]

    f = x0 * x3 * (x0 + x1 + x2) + x2
    g = cs.vertcat(
        x0 * x1 * x2 * x3,
        x0**2 + x1**2 + x2**2 + x3**2,
    )

    x_lb = cs.DM([1.0, 1.0, 1.0, 1.0])
    x_ub = cs.DM([5.0, 5.0, 5.0, 5.0])

    g_lb = cs.DM([25.0, 40.0])
    g_ub = cs.DM([cs.DM.inf(), 40.0])

    nlp = Nlp(
        x=x,
        x_lb=x_lb,
        x_ub=x_ub,
        f=f,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )
    x0_init = [1.0, 5.0, 5.0, 1.0]
    return nlp, x0_init


def hs015() -> tuple[Nlp, list[float]]:
    """Construct the Hock-Schittkowski #15 NLP and its standard starting point."""
    x = cs.MX.sym("x", 2, 1)
    x0, x1 = x[0], x[1]

    f = 100.0 * (x1 - x0**2) ** 2 + (1.0 - x0) ** 2
    g = cs.vertcat(
        x0 * x1 - 1.0,
        x0 + x1**2,
    )

    x_lb = cs.DM([-cs.inf, -cs.inf])
    x_ub = cs.DM([0.5, cs.inf])

    g_lb = cs.DM([0.0, 0.0])
    g_ub = cs.DM([cs.inf, cs.inf])

    nlp = Nlp(
        x=x,
        x_lb=x_lb,
        x_ub=x_ub,
        f=f,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )
    x0_init = [-2.0, 1.0]
    return nlp, x0_init


def racecar_ocp(n: int = 200):
    """
    Minimum-time racecar optimal control problem transcribed into an NLP.

    States:  X = [pos; speed], shape (2, N + 1)
    Control: U = [throttle], shape (1, N)
    Time:    T (scalar >= 0)
    """
    N = n
    X = cs.MX.sym("X", 2, N + 1)
    U = cs.MX.sym("U", 1, N)
    T = cs.MX.sym("T")

    x_var = cs.vertcat(cs.vec(X), cs.vec(U), T)
    inf = float("inf")

    x_lb = cs.vertcat(
        cs.DM([-inf] * (2 * (N + 1))),
        cs.DM.zeros(N),
        cs.DM([0.0]),
    )
    x_ub = cs.vertcat(
        cs.DM([inf] * (2 * (N + 1))),
        cs.DM.ones(N),
        cs.DM([inf]),
    )

    xs = cs.SX.sym("xs", 2, 1)
    us = cs.SX.sym("us", 1, 1)
    ts = cs.SX.sym("ts", 1, 1)
    ode = cs.Function("ode", [xs, us], [cs.vertcat(xs[1], us - xs[1])])

    k1 = ode(xs, us)
    k2 = ode(xs + 0.5 * ts * k1, us)
    k3 = ode(xs + 0.5 * ts * k2, us)
    k4 = ode(xs + ts * k3, us)
    rk4_step = xs + (ts / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    x_next = cs.Function("x_next", [xs, us, ts], [rk4_step]).map(N, "serial")

    ps = cs.SX.sym("ps", 1, 1)
    limit = cs.Function("limit", [ps], [1.0 - 0.5 * cs.sin(2.0 * cs.pi * ps)]).map(
        N + 1, "serial"
    )

    dt = T / N
    pos = X[0, :]
    speed = X[1, :]

    g_list = []
    g_lb_list = []
    g_ub_list = []

    defect = cs.vec(X[:, 1:] - x_next(X[:, :-1], U, dt))
    g_list.append(defect)
    g_lb_list.append(cs.DM.zeros(defect.numel()))
    g_ub_list.append(cs.DM.zeros(defect.numel()))

    path = cs.vec(speed - limit(pos))
    g_list.append(path)
    g_lb_list.append(cs.DM([-inf] * path.numel()))
    g_ub_list.append(cs.DM.zeros(path.numel()))

    event = cs.vertcat(X[:, 0], pos[-1] - 1.0)
    g_list.append(event)
    g_lb_list.append(cs.DM.zeros(event.numel()))
    g_ub_list.append(cs.DM.zeros(event.numel()))

    g = cs.vcat(g_list)
    g_lb = cs.vcat(g_lb_list)
    g_ub = cs.vcat(g_ub_list)

    x0_X = np.zeros((2, N + 1), dtype=np.float64)
    x0_X[0, :] = np.linspace(0.0, 1.0, N + 1)
    x0_X[1, :] = 0.5
    x0_U = np.full((1, N), 0.5, dtype=np.float64)
    x0_T = np.array([2.0], dtype=np.float64)
    x0 = np.concatenate([x0_X.ravel(order="F"), x0_U.ravel(order="F"), x0_T])

    nlp = Nlp(
        x=x_var,
        f=T,
        x_lb=x_lb,
        x_ub=x_ub,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )
    return nlp, x0
