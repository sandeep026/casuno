import platform
import subprocess

import casadi as cs
import numpy as np
import unopy

from casuno.nlp import Nlp

if platform.system() == "Windows":
    subprocess.run("chcp 65001", shell=True)


def get_callbacks(nlp: Nlp):
    x = nlp.x
    f = nlp.f
    objective = objective_data(x, f)
    nx = x.numel()
    lam_f = cs.MX.sym("lam_f")
    lag_f = f * lam_f
    if nlp.g is not None:
        g = nlp.g
        constraints = constraints_data(x, g)
        ng = g.numel()
        lam_g = cs.MX.sym("lam_g", ng, 1)
        lag_g = cs.dot(lam_g, g)
        lag = lag_f - lag_g
    else:
        ng = 0
        constraints = {}
        lam_g = cs.MX.sym("lam_g", ng, 1)
        lag = lag_f + 0
    lagrangian = lagrangian_data(x, lam_f, lam_g, lag)
    bounds = get_bounds(nlp)
    return objective, constraints, lagrangian, bounds


def get_bounds(nlp: Nlp):
    bounds = {}
    bounds["x_lb"] = nlp.x_lb.toarray().ravel().tolist()
    bounds["x_ub"] = nlp.x_ub.toarray().ravel().tolist()
    if nlp.g is None:
        bounds["g_lb"] = []
        bounds["g_ub"] = []
    else:
        bounds["g_lb"] = nlp.g_lb.toarray().ravel().tolist()
        bounds["g_ub"] = nlp.g_ub.toarray().ravel().tolist()
    return bounds


def objective_data(x, f):
    objective = {}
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

    objective["value"] = get_objective
    objective["gradient"] = get_gradient

    return objective


def constraints_data(x, g):
    constraints = {}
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

    constraints["jacobian_nnz"] = num_jac_nonzeros
    constraints["jacobian_r"] = jac_row_indices
    constraints["jacobian_c"] = jac_col_indices
    constraints["value"] = get_constraint
    constraints["jacobian"] = get_jacobian

    return constraints


def lagrangian_data(x, lam_f, lam_g, lag):
    lagrangian = {}
    nx = x.numel()
    ng = lam_g.numel()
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
        if evaluate_at_x:
            hv_obj_mult_buf[0] = obj_multiplier
            fb_hv.set_arg(0, memoryview(x_arr))
            mult_view = memoryview(empty_mult_buf) if ng == 0 else memoryview(mult_arr)
            fb_hv.set_arg(2, mult_view)

        fb_hv.set_arg(3, memoryview(v_arr))
        fb_hv.set_res(0, memoryview(hv_vals))
        eval_hv()

    lagrangian["hessian_nnz"] = num_hessian_nonzeros
    lagrangian["hessian_r"] = hessian_row_indices
    lagrangian["hessian_c"] = hessian_col_indices
    lagrangian["hessian"] = lagrangian_hessian
    lagrangian["hvp"] = lagrangian_hessian_operator

    return lagrangian


def set_unomodel(nlp: Nlp, x0, hvp: bool = False):

    obj, con, lag, bou = get_callbacks(nlp)

    model = unopy.Model(
        unopy.PROBLEM_NONLINEAR,
        nlp.x.numel(),
        bou["x_lb"],
        bou["x_ub"],
        unopy.ZERO_BASED_INDEXING,
    )

    model.set_objective(unopy.MINIMIZE, obj["value"], obj["gradient"])

    if nlp.g is not None:
        model.set_constraints(
            nlp.g.numel(),
            con["value"],
            bou["g_lb"],
            bou["g_ub"],
            con["jacobian_nnz"],
            con["jacobian_r"],
            con["jacobian_c"],
            con["jacobian"],
        )

    model.set_lagrangian_hessian(
        lag["hessian_nnz"],
        unopy.LOWER_TRIANGLE,
        lag["hessian_r"],
        lag["hessian_c"],
        lag["hessian"],
    )

    model.set_lagrangian_sign_convention(unopy.MULTIPLIER_NEGATIVE)
    if hvp:
        model.set_lagrangian_hessian_operator(lag["hvp"])
    print(type(x0))
    model.set_initial_primal_iterate(np.array(x0))
    return model


def print_stats(result) -> None:

    # left, sep, right = s.partition(".")
    print(f"Optimization Status: {result.optimization_status}")
    print(f"Solution Status    : {result.solution_status}")
    print(f"Objective Value    : {result.solution_objective}")
    print(f"cpu                : {result.cpu_time}")
    print(f"iterations         : {result.number_iterations}")
