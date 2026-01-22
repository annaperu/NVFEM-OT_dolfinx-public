from dolfinx import fem, log
import dolfinx.fem.petsc as fem_petsc
from petsc4py import PETSc
PETSc.Sys.popSignalHandler() 

from ufl import dx, ds, grad, FacetNormal

from basix import CellType as BasixCell
from basix.ufl import element, mixed_element

from ufl import sqrt
from ufl import ln

from scifem import create_real_functionspace

from utils import *

import numpy as np
import pyvista as pv
from dolfinx import io
from dolfinx import geometry
from dolfinx import plot
import matplotlib.pyplot as plt
import math

import dolfinx.plot as dplot

import matplotlib.tri as mtri

from dolfinx.fem.petsc import NonlinearProblem

import gc
# from dolfinx.cpp.fem import create_nonmatching_meshes_interpolation_data



def _local_cells(mesh) -> np.ndarray:
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, tdim)
    n_local = mesh.topology.index_map(tdim).size_local
    return np.arange(n_local, dtype=np.int32)

class NVFEM_OT: 
    def __init__(self, mesh, inits, u_ex, grad_u_ex, hess_u_ex,
                    distfunc=unitcircledist, f=None, deg=1,
                    max_it=10, tol=1e-14, penalty=1):
        
        '''
        mesh:                mesh
        inits:               initialization for the Newton algorithm given as lambda functions
        u_ex:                true solution if known to compute errors
        grad_u_ex:           true solution if known to compute errors
        hess_u_ex:           true solution if known to compute errors
        distfunc:            distance function for the boundary term
        f:                   rhs
        deg:                 degree of FE
        max_it:              max iteratations Newton
        tol:                 tolerance Newton
        penalty:             multiplication factor for the boundary term (0 --> 1, 1 --> 1/h, 2 --> h)
        '''

        self.mesh = mesh
        self.xx = ufl.SpatialCoordinate(self.mesh)
        self.inits = inits
        self.u_ex = u_ex
        self.grad_u_ex = grad_u_ex
        self.hess_u_ex = hess_u_ex

        self.deg = deg
        self.tol = tol
        self.max_it = max_it

        self.dist_func = distfunc
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.rank

        self.dolfinx_to_basix = {
            "triangle": BasixCell.triangle,
            "tetrahedron": BasixCell.tetrahedron,
            "quadrilateral": BasixCell.quadrilateral,
            "hexahedron": BasixCell.hexahedron,
        }
        self.cell_name = self.mesh.topology.cell_type.name
        self.cell = self.dolfinx_to_basix[self.cell_name]

        if f is None:
            self.f = lambda x, ux, uy: 1.0 + 0.0 * x[0] * ux * uy
        else:
            self.f = f

        if penalty == 0:
            self.penalty= 1.
        elif penalty == 1:
            self.penalty= 1. / ufl.CellDiameter(self.mesh)
        elif penalty == 2:
            self.penalty= ufl.CellDiameter(self.mesh)



    def assemble_spaces(self):
        self.Pk = element("Lagrange", self.cell, self.deg)
        self.mixed_el6 = mixed_element(
            [self.Pk, self.Pk, self.Pk, self.Pk, self.Pk, self.Pk]
        )   # uh, H00, H11, H01, duhx, duhy
        self.S6 = fem.functionspace(self.mesh, self.mixed_el6)

        # Unknowns/test functions
        self.U6 = fem.Function(self.S6, name="U6")
        self.V6 = ufl.TestFunction(self.S6)
        self.uh, self.H00, self.H11, self.H01, self.duhx, self.duhy = ufl.split(self.U6)
        self.vh, self.phi00, self.phi11, self.phi01, self.duhxt, self.duhyt = self.V6

        # Global real space (Lagrange multiplier)
        self.R = create_real_functionspace(self.mesh)
        self.mu = fem.Function(self.R, name="mu")
        self.eta = ufl.TestFunction(self.R)

        self.n = FacetNormal(self.mesh)

    def initialize_init(self):
        for i, gfun in enumerate(self.inits):
            self.U6.sub(i).interpolate(gfun)
        self.U6.x.scatter_forward()
        self.mu.x.array[:] = 0.0
        self.mu.x.scatter_forward()

        self.n6 = self.S6.dofmap.index_map.size_local * self.S6.dofmap.index_map_bs
        self.nr = self.R.dofmap.index_map.size_local * self.R.dofmap.index_map_bs


    def initialize(self, U6_old, mu_old):
        cells_to = _local_cells(self.mesh) 

        for j in range(self.U6.function_space.num_sub_spaces):
            u_to = self.U6.sub(j)
            u_fr = U6_old.sub(j)

            V_to = u_to.function_space
            V_fr = u_fr.function_space

            interp_data = fem.create_interpolation_data(V_to, V_fr, cells_to)
            u_to.interpolate_nonmatching(u_fr, cells_to, interp_data)

        self.U6.x.scatter_forward()

        self.mu.x.array[:] = mu_old.x.array[:]
        self.mu.x.scatter_forward()

        self.n6 = self.S6.dofmap.index_map.size_local * self.S6.dofmap.index_map_bs
        self.nr = self.R.dofmap.index_map.size_local * self.R.dofmap.index_map_bs


    def assemble_functional(self):
        self.F0 = (
            (self.H00 * self.phi00 + grad(self.phi00)[0] * self.duhx) * dx
            + (self.H11 * self.phi11 + grad(self.phi11)[1] * self.duhy) * dx
            + (self.H01 * self.phi01 + 0.5 * grad(self.phi01)[1] * self.duhx + 0.5 * grad(self.phi01)[0] * self.duhy) * dx
            - (self.phi00 * self.n[0]) * self.duhx * ds
            - (self.phi11 * self.n[1]) * self.duhy * ds
            - 0.5 * (self.phi01 * self.n[1]) * self.duhx * ds
            - 0.5 * (self.phi01 * self.n[0]) * self.duhy * ds
            + ((grad(self.uh)[0] - self.duhx) * self.duhxt
                + (grad(self.uh)[1] - self.duhy) * self.duhyt) * dx
            + (self.mu * self.vh) * dx
            + (self.penalty** 2) * (self.dist_func(self.duhx, self.duhy) * self.vh) * ds
            + (-self.H00 * self.H11 + self.H01 * self.H01
                + self.f(self.xx, self.duhx, self.duhy)) * self.vh * dx
        )

        # Global mean constraint: zero average
        self.F1 = (self.uh * self.eta) * dx

        # Jacobian blocks
        self.J00 = ufl.derivative(self.F0, self.U6)
        self.J01 = ufl.derivative(self.F0, self.mu)
        self.J10 = ufl.derivative(self.F1, self.U6)

        self.F0_form = fem.form(self.F0)
        self.F1_form = fem.form(self.F1)
        self.J00_form = fem.form(self.J00)
        self.J01_form = fem.form(self.J01)
        self.J10_form = fem.form(self.J10)

    def newton_solver(self, linesearch):

        petsc_options = {
            "snes_type": "newtonls",
            "snes_linesearch_type": linesearch,
            "snes_rtol": self.tol,
            "snes_atol": self.tol,
            "snes_max_it": self.max_it,
            "ksp_type": "gmres",
            "pc_type": "lu",
        }

        problem = NonlinearProblem(
            [self.F0_form, self.F1_form],
            [self.U6, self.mu],
            J=[[self.J00_form, self.J01_form],
            [self.J10_form, None]],
            kind="nest",
            petsc_options_prefix="nvfem_ot_",
            petsc_options=petsc_options,
        )

        snes = problem.solver

        try:
            problem.solve()

            converged = snes.getConvergedReason()
            num_iter = snes.getIterationNumber()
            if converged <= 0:
                print(f"Solver did not converge, got {converged}. Stopped at iteration {num_iter}.")
            else:
                print(f"Solver converged after {num_iter} iterations with converged reason {converged}.")
            return converged

        finally:
            try:
                snes.destroy()
            except Exception:
                print("in exception")
                pass

            snes = None
            problem = None

            gc.collect()

            
    def solve_OT(self, flag_assembly=True, linesearch = "basic"):
        if flag_assembly:
            self.assemble_spaces()
            self.initialize_init()
            print("assembled spaces")
        self.assemble_functional()
        print("assembled functional")

        flag_convergence = self.newton_solver(linesearch)
        print("solved newton")

        return flag_convergence

    def compute_errors(self):
        x = ufl.SpatialCoordinate(self.mesh)

        dxm = ufl.dx(domain=self.mesh)
        area = fem.assemble_scalar(fem.form(1.0 * dxm))
        mean_u_star = fem.assemble_scalar(fem.form(self.u_ex(self.xx) * dxm)) / area
        
        self.u_ex = self.u_ex(self.xx)-mean_u_star

        uh, H00, H11, H01, duhx, duhy = ufl.split(self.U6)

        #L2 error:
        e = uh - self.u_ex
        L2_err_sq = fem.assemble_scalar(fem.form(e**2 * dx))
        self.L2_err = np.sqrt(L2_err_sq)

        #H1 error:
        grad_e = ufl.grad(uh) - self.grad_u_ex(self.xx)
        H1_semi_sq = fem.assemble_scalar(fem.form(ufl.inner(grad_e, grad_e) * dx))
        self.H1_semi = np.sqrt(H1_semi_sq)

        #H1 error post-processed:
        grad_e_pp = ufl.as_vector((duhx, duhy)) - self.grad_u_ex(self.xx)
        H1_semi_sq_pp = fem.assemble_scalar(fem.form(ufl.inner(grad_e_pp, grad_e_pp) * dx))
        self.H1_semi_pp = np.sqrt(H1_semi_sq_pp)

        if self.rank == 0:
            print("\n==== Error norms ====")
            print(f"L2 error     : {self.L2_err:.6e}")
            print(f"H1 error     : {self.H1_semi:.6e}")
            print(f"H1 error pp  : {self.H1_semi_pp:.6e}")


    def compute_errors_numpy(self, grad_u_ex_numpy):

        dxm = ufl.dx(domain=self.mesh)

        uh, H00, H11, H01, duhx, duhy = ufl.split(self.U6)

        Ve = element("Lagrange", self.cell, self.deg, shape=(self.mesh.topology.dim,))
        Vg = fem.functionspace(self.mesh, Ve)

        grad_u_ex_fun = fem.Function(Vg, name="grad_u_ex")

        def grad_u_ex_wrapper(x):
            return grad_u_ex_numpy(x)

        grad_u_ex_fun.interpolate(grad_u_ex_wrapper)

        grad_exact = grad_u_ex_fun

        # === H1 seminorm error ===
        grad_e = ufl.grad(uh) - grad_exact
        H1_semi_sq = fem.assemble_scalar(fem.form(ufl.inner(grad_e, grad_e) * dxm))
        self.H1_semi = np.sqrt(H1_semi_sq)

        # === H1 seminorm error (postprocessed) ===
        grad_e_pp = ufl.as_vector((duhx, duhy)) - grad_exact
        H1_semi_sq_pp = fem.assemble_scalar(fem.form(ufl.inner(grad_e_pp, grad_e_pp) * dxm))
        self.H1_semi_pp = np.sqrt(H1_semi_sq_pp)

        if self.rank == 0:
            print("\n==== Error norms ====")
            print(f"H1 error     : {self.H1_semi:.6e}")
            print(f"H1 error pp  : {self.H1_semi_pp:.6e}")


    def visualize_sol(self, func_1, func_2, levels=30, shading="gouraud", plot_degree=1):

        mesh = func_1.function_space.mesh

        V_plot = fem.functionspace(mesh, ("Lagrange", plot_degree))

        u1_plot = fem.Function(V_plot, name=(func_1.name or "u1"))
        u2_plot = fem.Function(V_plot, name=(func_2.name or "u2"))

        u1_plot.interpolate(func_1)
        u2_plot.interpolate(func_2)

        cells, cell_types, coords = dplot.vtk_mesh(V_plot)

        triangles = cells.reshape(-1, 4)[:, 1:4]
        tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

        fvals_1 = u1_plot.x.array
        fvals_2 = u2_plot.x.array

        if MPI.COMM_WORLD.rank == 0:
            fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

            contour0 = axs[0].tricontourf(tri, fvals_1, levels=levels, shading=shading)
            contour1 = axs[1].tricontourf(tri, fvals_2, levels=levels, shading=shading)

            cbar = fig.colorbar(contour1, ax=axs, location="right", shrink=0.9, pad=0.05)

            axs[0].set_xlabel("x")
            axs[1].set_xlabel("x")
            axs[0].set_ylabel("y")
            axs[1].set_ylabel("y")

            axs[0].set_title(r"$(\nabla u)_x$")
            axs[1].set_title(r"$(\nabla u)_y$")

            plt.show()



    def visualize_displacement(self, func_1, func_2, levels=30, shading="gouraud"):

        Vsub_1 = func_1.function_space
        Vc_1, new2old_1 = Vsub_1.collapse()
        u_collapsed_1 = fem.Function(Vc_1, name=func_1.name or "u")
        u_collapsed_1.x.array[:] = func_1.x.array[new2old_1]

        cells, cell_types, coords = dplot.vtk_mesh(Vc_1)
        T_x_vals = u_collapsed_1.x.array

        Vsub_2 = func_2.function_space
        Vc_2, new2old_2 = Vsub_2.collapse()
        u_collapsed_2 = fem.Function(Vc_2, name=func_2.name or "u")
        u_collapsed_2.x.array[:] = func_2.x.array[new2old_2]
        T_y_vals = u_collapsed_2.x.array

        disp_x = T_x_vals - coords[:, 0]
        disp_y = T_y_vals - coords[:, 1]

        triangles = cells.reshape(-1, 4)[:, 1:4]
        tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

        if MPI.COMM_WORLD.rank == 0:
            fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

            contour0 = axs[0].tricontourf(tri, disp_x, levels=levels, shading=shading)
            contour1 = axs[1].tricontourf(tri, disp_y, levels=levels, shading=shading)

            cbar = fig.colorbar(contour1, ax=axs, location="right",
                                shrink=0.9, pad=0.05)
            cbar.set_label("displacement")

            axs[0].set_xlabel("x")
            axs[1].set_xlabel("x")
            axs[0].set_ylabel("y")
            axs[1].set_ylabel("y")

            axs[0].set_title(r"$d_x = (\nabla u)_x - x$")
            axs[1].set_title(r"$d_y = (\nabla u)_y - y$")

            plt.show()

    def visualize_error(self, func_1, func_2, grad_ex_numpy, levels=30, shading="gouraud"):

        Vsub_1 = func_1.function_space
        Vc_1, new2old_1 = Vsub_1.collapse()

        u_ex_x = fem.Function(Vc_1, name="u_ex_x")

        def grad_ex_x(x):
            vals = grad_ex_numpy(x)          # shape (2, N)
            return np.array([vals[0, :]])    # shape (1, N) for scalar space

        u_ex_x.interpolate(grad_ex_x)

        u_err_x = fem.Function(Vc_1, name="err_x")
        u_err_x.x.array[:] = func_1.x.array[new2old_1] - u_ex_x.x.array
        cells, cell_types, coords = dplot.vtk_mesh(Vc_1)
        fvals_1 = u_err_x.x.array

        Vsub_2 = func_2.function_space
        Vc_2, new2old_2 = Vsub_2.collapse()

        u_ex_y = fem.Function(Vc_2, name="u_ex_y")

        def grad_ex_y(x):
            vals = grad_ex_numpy(x)          # shape (2, N)
            return np.array([vals[1, :]])    # shape (1, N)

        u_ex_y.interpolate(grad_ex_y)

        u_err_y = fem.Function(Vc_2, name="err_y")
        u_err_y.x.array[:] = func_2.x.array[new2old_2] - u_ex_y.x.array
        fvals_2 = u_err_y.x.array

        triangles = cells.reshape(-1, 4)[:, 1:4]
        tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

        if MPI.COMM_WORLD.rank == 0:
            fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

            contour0 = axs[0].tricontourf(tri, fvals_1, levels=levels)
            contour1 = axs[1].tricontourf(tri, fvals_2, levels=levels)

            fig.colorbar(contour1, ax=axs, location="right", shrink=0.9, pad=0.05)

            axs[0].set_xlabel("x")
            axs[1].set_xlabel("x")
            axs[0].set_ylabel("y")
            axs[1].set_ylabel("y")

            axs[0].set_title(r"Pointwise error in $(\nabla u)_x$")
            axs[1].set_title(r"Pointwise error in $(\nabla u)_y$")

            plt.show()
