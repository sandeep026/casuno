from dataclasses import dataclass, field
from typing import Any

import casadi as cs
import numpy as np
import unopy


@dataclass
class Nlp:
    x: cs.MX
    x_lb: cs.DM | None = field(default=None)
    x_ub: cs.DM | None = field(default=None)
    f: cs.MX | None = field(default=None)
    g: cs.MX | None = field(default=None)
    g_lb: cs.DM | None = field(default=None)
    g_ub: cs.DM | None = field(default=None)

    def __post_init__(self):

        self.set_defaults()
        self.typechecks()
        self.scopechecks()
        self.shapechecks()
        self.boundchecks()

    def set_defaults(self):

        if self.f is None:
            self.f = cs.MX(0)

        if self.x_lb is None:
            self.x_lb = cs.DM([-cs.DM.inf()] * self.x.numel())
        if self.x_ub is None:
            self.x_ub = cs.DM([cs.DM.inf()] * self.x.numel())

        if self.g is None:
            self.g_lb = None
            self.g_ub = None

    def typechecks(self):
        names = ["x_lb", "x_ub", "g_lb", "g_ub"]
        for name in names:
            if getattr(self, name) is not None and not isinstance(
                getattr(self, name), cs.DM
            ):
                raise TypeError(f"{name} must be a DM")

        names = ["x", "f", "g"]
        for name in names:
            if getattr(self, name) is not None and not isinstance(
                getattr(self, name), (cs.MX)
            ):
                raise TypeError(f"{name} must be a MX")

    def scopechecks(self):
        #        if not self.x.is_symbolic():
        #            raise ValueError("x must be pure symbolic primitive")
        if self.g is not None and Nlp._undeclared_mx_deps(self.g, self.x):
            raise ValueError("g is not constructed using x alone")
        if Nlp._undeclared_mx_deps(self.f, self.x):
            raise ValueError("f is not constructed using x alone")

    @staticmethod
    def _undeclared_mx_deps(expr: cs.MX, x: cs.MX) -> list[cs.MX]:
        x_syms = {(v.name(), v.shape) for v in cs.symvar(x)}
        return [v for v in cs.symvar(expr) if (v.name(), v.shape) not in x_syms]

    def shapechecks(self):
        if self.f.shape != (1, 1):
            raise ValueError(
                f"Objective must be a scalar but recieved shape {self.f.shape}"
            )

        if not (self.x.shape == self.x_lb.shape == self.x_ub.shape):
            raise ValueError(
                f"Decision vector dimension ({self.x.shape}) don't match\
                the bounds x_lb ({self.x_lb.shape}) and x_ub ({self.x_ub.shape})"
            )

        if self.g is not None and not (
            self.g.shape == self.g_lb.shape == self.g_ub.shape
        ):
            raise ValueError(
                f"Constraint vector g dimension ({self.g.shape}) don't match\
                the bounds g_lb ({self.g_lb.shape}) and g_ub ({self.g_ub.shape})"
            )

    def boundchecks(self):
        if (cs.sum1(self.x_lb > self.x_ub)) >= 1:
            raise ValueError("x_lb must be lower than x_ub")

        if self.g is not None and (cs.sum1(self.g_lb > self.g_ub)) >= 1:
            raise ValueError("g_lb must be lower than g_ub")


def casuno(nlp: Nlp, x0: list) -> Any:
    """
    translate casadi Nlp to unopy object
    """
    # extract decision vector objective constraint metadata
    x = nlp.x
    f = nlp.f
    g = nlp.g
    nx = x.numel()
    if g is not None:
        ng = g.numel()
    else:
        ng = 0
    lam_g = cs.MX.sym("lam_g", ng, 1)

    # constants
    g_lb = (nlp.g_lb).full().flatten().tolist()
    g_ub = (nlp.g_ub).full().flatten().tolist()

    x_lb = (nlp.x_lb).full().flatten().tolist()
    x_ub = (nlp.x_ub).full().flatten().tolist()

    # casadi functions for numerical evaluation
    lam_f = cs.MX.sym("lam_f")
    lag = f * lam_f
    if ng:
        lag = lag - lam_g.T @ g
    # uno needs lower triangular part of hessian
    H, _ = cs.hessian(lag, x)
    H_lower = cs.tril(H)
    # extract nonzero entries using indices
    H_sp = H_lower.sparsity()
    hessian_row_indices, hessian_column_indices = H_sp.get_triplet()
    num_hessian_nonzeros = H_sp.nnz()
    H_func = cs.Function("H", [x, lam_f, lam_g], [H_lower])
    # based on example for unopy types of arguments for these funcs. need clarity
    if ng == 0:
        mult_arr = cs.DM([])

    fb_h, eval_hess = H_func.buffer()
    obj_mult_buf = np.zeros(1, dtype=np.float64)
    fb_h.set_arg(1, memoryview(obj_mult_buf))

    def lagrangian_hessian(x_arr, obj_multiplier, mult_arr, hess_vals):
        obj_mult_buf[0] = obj_multiplier
        fb_h.set_arg(0, memoryview(x_arr))
        fb_h.set_arg(2, memoryview(mult_arr))
        fb_h.set_res(0, memoryview(hess_vals))
        eval_hess()

    # hessian vector product for Kyrlov methods (faster)
    grad_L = cs.gradient(lag, x)
    v_sym = cs.MX.sym("v", x.numel())
    h_v_prod = cs.jtimes(grad_L, x, v_sym)
    hv_func = cs.Function("hv", [x, lam_f, lam_g, v_sym], [h_v_prod])

    fb_hv, eval_hv = hv_func.buffer()
    hv_obj_mult_buf = np.zeros(1, dtype=np.float64)
    fb_hv.set_arg(1, memoryview(hv_obj_mult_buf))

    def lagrangian_hessian_operator(x_arr, obj_multiplier, mult_arr, v_arr, hv_vals):
        hv_obj_mult_buf[0] = obj_multiplier
        fb_hv.set_arg(0, memoryview(x_arr))
        fb_hv.set_arg(2, memoryview(mult_arr))
        fb_hv.set_arg(3, memoryview(v_arr))
        fb_hv.set_res(0, memoryview(hv_vals))
        eval_hv()

    # casadi funcs. to unopy funcs.
    obj_func = cs.Function("obj", [x], [f])
    grad_func = cs.Function("grad", [x], [cs.gradient(f, x)])
    con_func = cs.Function("con", [x], [g])
    jac_func = cs.Function("jac_f", [x], [cs.jacobian(g, x)])

    # jacobian needs only nonzero entries
    # sniff it out using sparsity class
    jac_sparsity = jac_func.sparsity_out(0)
    num_jac_nonzeros = jac_sparsity.nnz()
    jac_row_indices, jac_col_indices = jac_sparsity.get_triplet()

    # unopy compatible functions
    # Objective
    fb_obj, eval_obj = obj_func.buffer()
    obj_out_buf = np.zeros(1, dtype=np.float64)
    fb_obj.set_res(0, memoryview(obj_out_buf))

    # Gradient
    fb_grad, eval_grad = grad_func.buffer()

    # Constraints
    fb_con, eval_con = con_func.buffer()

    # Jacobian (nonzero entries only, matching nnz() order)
    fb_jac, eval_jac = jac_func.buffer()

    # uno-compatible functions
    def get_objective(x_arr):
        fb_obj.set_arg(0, memoryview(x_arr))
        eval_obj()
        return obj_out_buf[0]

    def get_gradient(x_arr, gradient):
        fb_grad.set_arg(0, memoryview(x_arr))
        fb_grad.set_res(0, memoryview(gradient))
        eval_grad()

    def get_constraint(x_arr, constraint):
        fb_con.set_arg(0, memoryview(x_arr))
        fb_con.set_res(0, memoryview(constraint))
        eval_con()

    def get_jacobian(x_arr, jacobian):
        fb_jac.set_arg(0, memoryview(x_arr))
        fb_jac.set_res(0, memoryview(jacobian))
        eval_jac()

    # cannot extract simple bounds on dec. vars. directly
    # additional steps required
    # assume unbounded but limit in nonlinear constraints
    model = unopy.Model(
        unopy.PROBLEM_NONLINEAR,  # api to specify type of optimization?
        nx,
        x_lb,
        x_ub,
        unopy.ZERO_BASED_INDEXING,
    )

    model.set_objective(unopy.MINIMIZE, get_objective, get_gradient)
    if ng > 0:
        model.set_constraints(
            ng,
            get_constraint,
            g_lb,
            g_ub,
            num_jac_nonzeros,
            jac_row_indices,
            jac_col_indices,
            get_jacobian,
        )

    model.set_lagrangian_hessian(
        num_hessian_nonzeros,
        unopy.LOWER_TRIANGLE,
        hessian_row_indices,
        hessian_column_indices,
        lagrangian_hessian,
    )
    model.set_lagrangian_sign_convention(unopy.MULTIPLIER_NEGATIVE)
    # model.set_lagrangian_hessian_operator(lagrangian_hessian_operator)

    # guess for decision vector
    model.set_initial_primal_iterate(x0)
    return model


def print_stats(result) -> None:
    print(f"Optimization Status: {result.optimization_status}")
    print(f"Solution Status    : {result.solution_status}")
    print(f"Objective Value    : {result.solution_objective}")
    print(f"cpu                : {result.cpu_time}")
    print(f"iterations         : {result.number_iterations}")


def make_hs071() -> tuple[Nlp, cs.DM]:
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


def make_hs015() -> tuple[Nlp, cs.DM]:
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


if __name__ == "__main__":
    nlp, x0 = make_hs071()
    # nlp, x0 = racecar_ocp(n=5000)
    unomodel = casuno(nlp, x0)
    solver = unopy.UnoSolver()
    solver.set_preset("ipopt")
    solver.set_option("hessian_model", "exact")
    solver.set_option("inertia_correction_strategy", "primal")
    result = solver.optimize(unomodel)
    print_stats(result=result)
