import casadi as cs

from casuno.nlp import Nlp


def make_hs071() -> tuple[Nlp, list[float]]:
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
    g_ub = cs.DM([cs.inf, 40.0])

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


def make_hs015() -> tuple[Nlp, list[float]]:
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


def _rk4_step_function() -> cs.Function:
    """Single-interval RK4 integrator: (x_k, u_k, dt) -> x_{k+1}."""
    xk = cs.MX.sym("xk", 2, 1)
    uk = cs.MX.sym("uk", 1, 1)
    dt = cs.MX.sym("dt", 1, 1)

    ode = lambda x, u: cs.vertcat(x[1], u - x[1])
    k1 = ode(xk, uk)
    k2 = ode(xk + 0.5 * dt * k1, uk)
    k3 = ode(xk + 0.5 * dt * k2, uk)
    k4 = ode(xk + dt * k3, uk)
    x_next = xk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return cs.Function("rk4_step", [xk, uk, dt], [x_next])


def _speed_limit_function() -> cs.Function:
    """Track speed limit: pos -> 1 - 0.5 * sin(2 * pi * pos)."""
    pos = cs.MX.sym("pos", 1, 1)
    limit = 1.0 - 0.5 * cs.sin(2.0 * np.pi * pos)
    return cs.Function("speed_limit", [pos], [limit])


def make_car_race_nlp(N: int = 100) -> tuple[Nlp, list[float]]:
    """Recreate the CasADi car-race OCP in Nlp using serial Function.map."""
    # Decision vector z = [X_flat (2*(N+1)), U_flat (N), T (1)]
    X = cs.MX.sym("X", 2, N + 1)
    U = cs.MX.sym("U", 1, N)
    T = cs.MX.sym("T", 1, 1)
    z = cs.vertcat(cs.vec(X), cs.vec(U), T)

    dt = T / N

    # 1. Serial mapped RK4 shooting gaps: X[:, 1:] - rk4_map(X[:, :-1], U, dt_vec) == 0
    rk4 = _rk4_step_function()
    rk4_serial = rk4.map(N, "serial")
    dt_vec = cs.repmat(dt, 1, N)
    x_pred = rk4_serial(X[:, :-1], U, dt_vec)
    g_dyn = cs.vec(X[:, 1:] - x_pred)

    # 2. Serial mapped speed limit margin: limit(X[0, :]) - X[1, :] >= 0
    limit_fn = _speed_limit_function()
    limit_serial = limit_fn.map(N + 1, "serial")
    g_path = cs.vec(limit_serial(X[0, :]) - X[1, :])

    # 3. Boundary conditions
    g_bc = cs.vertcat(
        X[0, 0],  # pos[0] == 0
        X[1, 0],  # speed[0] == 0
        X[0, -1] - 1.0,  # pos[-1] == 1
    )

    g = cs.vertcat(g_dyn, g_path, g_bc)
    f = T

    # Variable bounds (matching vec(X), vec(U), T layout)
    x_lb_X = -np.inf * np.ones((2, N + 1))
    x_ub_X = np.inf * np.ones((2, N + 1))

    x_lb_U = np.zeros((1, N))
    x_ub_U = np.ones((1, N))

    x_lb = cs.DM(
        np.concatenate([x_lb_X.ravel(order="F"), x_lb_U.ravel(order="F"), [0.0]])
    )
    x_ub = cs.DM(
        np.concatenate([x_ub_X.ravel(order="F"), x_ub_U.ravel(order="F"), [np.inf]])
    )

    # Constraint bounds
    n_dyn = g_dyn.numel()
    n_path = g_path.numel()
    g_lb = cs.DM(np.concatenate([np.zeros(n_dyn), np.zeros(n_path), [0.0, 0.0, 0.0]]))
    g_ub = cs.DM(
        np.concatenate([np.zeros(n_dyn), np.full(n_path, np.inf), [0.0, 0.0, 0.0]])
    )

    nlp = Nlp(
        x=z,
        x_lb=x_lb,
        x_ub=x_ub,
        f=f,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )

    # Initial guess as list[float]: speed = 1, T = 1, rest 0
    X0 = np.zeros((2, N + 1))
    X0[1, :] = 1.0
    U0 = np.zeros((1, N))
    z0: list[float] = (
        np.concatenate([X0.ravel(order="F"), U0.ravel(order="F"), [1.0]])
        .astype(np.float64)
        .tolist()
    )
    return nlp, z0


def racecar_ocp(n: int = 200) -> tuple[Nlp, list[float]]:
    """
    Racecar problem from CasADi repo, built in Nlp using serial Function.map.

    Returns
    -------
    tuple[Nlp, list[float]]
        (nlp, x0)
    """
    N = n

    X = cs.MX.sym("X", 2, N + 1)
    pos = X[0, :]
    speed = X[1, :]
    U = cs.MX.sym("U", 1, N)
    T = cs.MX.sym("T", 1, 1)
    z = cs.vertcat(cs.vec(X), cs.vec(U), T)

    xs = cs.SX.sym("xs", 2, 1)
    us = cs.SX.sym("us", 1, 1)
    ts = cs.SX.sym("ts", 1, 1)
    ode = cs.Function("f", [xs, us], [cs.vertcat(xs[1], us - xs[1])])

    k1 = ode(xs, us)
    k2 = ode(xs + ts / 2 * k1, us)
    k3 = ode(xs + ts / 2 * k2, us)
    k4 = ode(xs + ts * k3, us)
    x_next_fn = cs.Function(
        "x_next", [xs, us, ts], [xs + ts / 6 * (k1 + 2 * k2 + 2 * k3 + k4)]
    )
    x_next_map = x_next_fn.map(N, "serial")

    dt = T / N
    g_dyn = cs.vec(X[:, 1:] - x_next_map(X[:, 0:-1], U, dt))

    pos_s = cs.SX.sym("pos_s", 1, 1)
    limit_map = cs.Function(
        "limit", [pos_s], [1 - 0.5 * cs.sin(2 * cs.pi * pos_s)]
    ).map(N + 1, "serial")
    g_path = cs.vec(limit_map(pos) - speed)

    g_bc = cs.vertcat(
        pos[0],
        speed[0],
        pos[-1] - 1.0,
    )

    g = cs.vertcat(g_dyn, g_path, g_bc)
    f = T

    x_lb = cs.DM(
        np.concatenate(
            [
                np.full(2 * (N + 1), -np.inf),
                np.zeros(N),
                [0.0],
            ]
        )
    )
    x_ub = cs.DM(
        np.concatenate(
            [
                np.full(2 * (N + 1), np.inf),
                np.ones(N),
                [np.inf],
            ]
        )
    )

    n_dyn = g_dyn.numel()
    n_path = g_path.numel()
    g_lb = cs.DM(np.concatenate([np.zeros(n_dyn), np.zeros(n_path), [0.0, 0.0, 0.0]]))
    g_ub = cs.DM(
        np.concatenate([np.zeros(n_dyn), np.full(n_path, np.inf), [0.0, 0.0, 0.0]])
    )

    nlp = Nlp(
        x=z,
        x_lb=x_lb,
        x_ub=x_ub,
        f=f,
        g=g,
        g_lb=g_lb,
        g_ub=g_ub,
    )

    x0: list[float] = [1.0] * z.numel()
    return nlp, x0
