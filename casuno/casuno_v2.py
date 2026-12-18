import platform
import subprocess
from dataclasses import dataclass
from typing import Any

import casadi as cs
import numpy as np
import unopy

if platform.system() == "Windows":
    subprocess.run("chcp 65001", shell=True)


@dataclass
class Nlp:
    x: cs.MX
    x_lb: cs.DM
    x_ub: cs.DM
    g: cs.MX
    g_lb: cs.DM
    g_ub: cs.DM

    def __post_init__(self):

        names = ["x_lb", "x_ub", "g_lb", "g_ub"]
        for name in names:
            if not isinstance(getattr(self, name), cs.DM):
                raise TypeError(f"{name} must be a DM")

        names = ["x", "g"]
        for name in names:
            if not isinstance(getattr(self, name), (cs.MX)):
                raise TypeError(f"{name} must be a MX")

        if len(cs.symvar(self.g)) != 1:
            raise ValueError("g is not constructed using x alone")

        if not (self.x.shape == self.x_lb.shape == self.x_ub.shape):
            raise ValueError(
                f"Decision vector dimension ({self.x.shape}) don't match\
                the bounds x_lb ({self.x_lb.shape}) and x_ub ({self.x_ub.shape})"
            )

        if not (self.g.shape == self.g_lb.shape == self.g_ub.shape):
            raise ValueError(
                f"Constraint vector g dimension ({self.g.shape}) don't match\
                the bounds g_lb ({self.g_lb.shape}) and g_ub ({self.g_ub.shape})"
            )


def opti2unomodel(opti: cs.Opti, x0: list) -> Any:
    """
    translate casadi opti to unopy object
    """
    # extract decision vector objective constraint metadata
    x = opti.x
    f = opti.f
    g = opti.g
    nx = x.shape[0]
    ng = opti.ng
    lam_g = opti.lam_g

    # constants
    lbg = cs.evalf(opti.lbg).full().flatten().tolist()
    ubg = cs.evalf(opti.ubg).full().flatten().tolist()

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

    fb, eval_hess = H_func.buffer()
    obj_mult_buf = np.zeros(1, dtype=np.float64)
    fb.set_arg(1, memoryview(obj_mult_buf))

    def lagrangian_hessian(x_arr, obj_multiplier, mult_arr, hess_vals):
        obj_mult_buf[0] = obj_multiplier
        fb.set_arg(0, memoryview(x_arr))
        fb.set_arg(2, memoryview(mult_arr))
        fb.set_res(0, memoryview(hess_vals))
        eval_hess()

    # hessian vector product for Kyrlov methods (faster)
    grad_L = cs.gradient(lag, x)
    v_sym = cs.MX.sym("v", opti.nx)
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
        print(type(x_arr))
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
        [-float("inf")] * nx,
        [float("inf")] * nx,
        unopy.ZERO_BASED_INDEXING,
    )

    model.set_objective(unopy.MINIMIZE, get_objective, get_gradient)
    if ng > 0:
        model.set_constraints(
            ng,
            get_constraint,
            lbg,
            ubg,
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


#    from cProfile import Profile
#    import pstats
#    with Profile() as p:
#    stats=pstats.Stats(p).sort_stats('cumtime')
#    stats.print_stats(50)
