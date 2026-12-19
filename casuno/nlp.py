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


def casuno(nlp: Nlp, x0: list[float]) -> Any:
    """Translate CasADi Nlp to a unopy.Model using buffered Function evaluation."""
    x = nlp.x
    f = nlp.f
    g = nlp.g
    nx = x.numel()
    ng = g.numel() if g is not None else 0

    x_lb = nlp.x_lb.full().ravel().tolist()
    x_ub = nlp.x_ub.full().ravel().tolist()
    g_lb = nlp.g_lb.full().ravel().tolist() if ng > 0 else []
    g_ub = nlp.g_ub.full().ravel().tolist() if ng > 0 else []

    lam_f = cs.MX.sym("lam_f")
    lam_g = cs.MX.sym("lam_g", ng, 1)
    lag = f * lam_f - (lam_g.T @ g if ng > 0 else 0)

    # Lower-triangular Lagrangian Hessian
    H, _ = cs.hessian(lag, x)
    H_lower = cs.tril(H)
    H_sp = H_lower.sparsity()
    hessian_row_indices, hessian_col_indices = H_sp.get_triplet()
    num_hessian_nonzeros = H_sp.nnz()
    H_func = cs.Function("H", [x, lam_f, lam_g], [H_lower])

    fb_h, eval_hess = H_func.buffer()
    obj_mult_buf = np.zeros(1, dtype=np.float64)
    empty_mult_buf = np.zeros(0, dtype=np.float64)
    fb_h.set_arg(1, memoryview(obj_mult_buf))

    def lagrangian_hessian(x_arr, obj_multiplier, mult_arr, hess_vals):
        obj_mult_buf[0] = obj_multiplier
        fb_h.set_arg(0, memoryview(x_arr))
        mult_view = memoryview(empty_mult_buf) if ng == 0 else memoryview(mult_arr)
        fb_h.set_arg(2, mult_view)
        fb_h.set_res(0, memoryview(hess_vals))
        eval_hess()

    # hessian vector product for Kyrlov methods (faster)
    grad_L = cs.gradient(lag, x)
    v_sym = cs.MX.sym("v", nx)
    h_v_prod = cs.jtimes(grad_L, x, v_sym)
    hv_func = cs.Function("hv", [x, lam_f, lam_g, v_sym], [h_v_prod])

    fb_hv, eval_hv = hv_func.buffer()
    hv_obj_mult_buf = np.zeros(1, dtype=np.float64)
    fb_hv.set_arg(1, memoryview(hv_obj_mult_buf))

    def lagrangian_hessian_operator(
        x_arr, evaluate_at_x, obj_multiplier, mult_arr, v_arr, hv_vals
    ):
        hv_obj_mult_buf[0] = obj_multiplier
        fb_hv.set_arg(0, memoryview(x_arr))
        fb_hv.set_arg(2, memoryview(mult_arr))
        fb_hv.set_arg(3, memoryview(v_arr))
        fb_hv.set_res(0, memoryview(hv_vals))
        eval_hv()

    # Objective & gradient
    obj_func = cs.Function("obj", [x], [f])
    grad_func = cs.Function("grad", [x], [cs.gradient(f, x)])
    fb_obj, eval_obj = obj_func.buffer()
    fb_grad, eval_grad = grad_func.buffer()
    obj_out_buf = np.zeros(1, dtype=np.float64)
    fb_obj.set_res(0, memoryview(obj_out_buf))

    def get_objective(x_arr):
        fb_obj.set_arg(0, memoryview(x_arr))
        eval_obj()
        return float(obj_out_buf[0])

    def get_gradient(x_arr, gradient):
        fb_grad.set_arg(0, memoryview(x_arr))
        fb_grad.set_res(0, memoryview(gradient))
        eval_grad()

    model = unopy.Model(
        unopy.PROBLEM_NONLINEAR,
        nx,
        x_lb,
        x_ub,
        unopy.ZERO_BASED_INDEXING,
    )
    model.set_objective(unopy.MINIMIZE, get_objective, get_gradient)

    if ng > 0:
        con_func = cs.Function("con", [x], [g])
        jac_func = cs.Function("jac_g", [x], [cs.jacobian(g, x)])
        jac_sparsity = jac_func.sparsity_out(0)
        num_jac_nonzeros = jac_sparsity.nnz()
        jac_row_indices, jac_col_indices = jac_sparsity.get_triplet()

        fb_con, eval_con = con_func.buffer()
        fb_jac, eval_jac = jac_func.buffer()

        def get_constraint(x_arr, constraint):
            fb_con.set_arg(0, memoryview(x_arr))
            fb_con.set_res(0, memoryview(constraint))
            eval_con()

        def get_jacobian(x_arr, jacobian):
            fb_jac.set_arg(0, memoryview(x_arr))
            fb_jac.set_res(0, memoryview(jacobian))
            eval_jac()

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
        hessian_col_indices,
        lagrangian_hessian,
    )
    model.set_lagrangian_sign_convention(unopy.MULTIPLIER_NEGATIVE)
    model.set_lagrangian_hessian_operator(lagrangian_hessian_operator)
    model.set_initial_primal_iterate(x0)
    return model
