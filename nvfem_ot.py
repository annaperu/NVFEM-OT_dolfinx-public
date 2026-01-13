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
                    max_it=10, tol=1e-14, penalty=1, C_diffusion = 0):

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

        self.C = C_diffusion


    def destroy_petsc(self):
        # Destroy solver/preconditioner objects if they exist
        for name in ["ksp", "KSP", "_ksp", "solver", "_solver"]:
            if hasattr(self, name):
                obj = getattr(self, name)
                try:
                    obj.destroy()
                except Exception:
                    pass

        # Destroy matrices/vectors (typical names)
        for name in ["A", "_A", "J", "_J", "mat", "_mat", "b", "_b", "rhs", "_rhs",
                     "x", "_x", "res", "_res"]:
            if hasattr(self, name):
                obj = getattr(self, name)
                try:
                    obj.destroy()
                except Exception:
                    pass

        # If you have a PETSc SNES:
        for name in ["snes", "_snes", "SNES"]:
            if hasattr(self, name):
                obj = getattr(self, name)
                try:
                    obj.destroy()
                except Exception:
                    pass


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
        k = ufl.CellDiameter(self.mesh)
        self.F0 = (
            (self.H00 * self.phi00 + grad(self.phi00)[0] * self.duhx) * dx
            # + self.C * k**2 * dot(grad(self.H00), grad(self.phi00)) * dx  
            + (self.H11 * self.phi11 + grad(self.phi11)[1] * self.duhy) * dx
            # + self.C * k**2 * dot(grad(self.H11), grad(self.phi11)) * dx  
            + (self.H01 * self.phi01 + 0.5 * grad(self.phi01)[1] * self.duhx + 0.5 * grad(self.phi01)[0] * self.duhy) * dx
            # + self.C * k**2 * dot(grad(self.H01), grad(self.phi01)) * dx  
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


    # def visualize_sol(self, func_1, func_2, levels=30, shading="gouraud"):

    #     Vsub_1 = func_1.function_space

    #     Vc_1, new2old_1 = Vsub_1.collapse()
    #     u_collapsed_1 = fem.Function(Vc_1, name=func_1.name or "u")
    #     u_collapsed_1.x.array[:] = func_1.x.array[new2old_1]
    #     cells, cell_types, coords = dplot.vtk_mesh(Vc_1)
    #     fvals_1 = u_collapsed_1.x.array

    #     Vsub_2 = func_2.function_space
    #     Vc_2, new2old_2 = Vsub_2.collapse()

    #     u_collapsed_2 = fem.Function(Vc_2, name=func_2.name or "u")
    #     u_collapsed_2.x.array[:] = func_2.x.array[new2old_2]
    #     fvals_2 = u_collapsed_2.x.array


    #     # Build triangulation
    #     triangles = cells.reshape(-1, 4)[:, 1:4]
    #     tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

    #     if MPI.COMM_WORLD.rank == 0:
    #         fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

    #         contour0 = axs[0].tricontourf(tri, fvals_1, levels=levels)
    #         contour1 = axs[1].tricontourf(tri, fvals_2, levels=levels)

    #         cbar = fig.colorbar(contour1, ax=axs, location="right", shrink=0.9, pad=0.05)

    #         axs[0].set_xlabel("x")
    #         axs[1].set_xlabel("x")
    #         axs[0].set_ylabel("y")
    #         axs[1].set_ylabel("y")

    #         axs[0].set_title(r"$(\nabla u)_x$")
    #         axs[1].set_title(r"$(\nabla u)_y$")

    #         plt.show()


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


    def visualize_eigenvalues(self, levels=30, plot_degree=1):


        mesh = self.mesh

        V_plot = fem.functionspace(mesh, ("Lagrange", plot_degree))


        Vsub_1 = self.U6.split()[1].function_space
        Vc_1, new2old_1 = Vsub_1.collapse()
        h00 = fem.Function(Vc_1)
        h00.x.array[:] = self.U6.split()[1].x.array[new2old_1]

        cells, cell_types, coords = dplot.vtk_mesh(Vc_1)
        a = h00.x.array

        Vsub_2 = self.U6.split()[2].function_space
        Vc_2, new2old_2 = Vsub_2.collapse()
        h11 = fem.Function(Vc_2)
        h11.x.array[:] = self.U6.split()[2].x.array[new2old_2]
        c = h11.x.array

        Vsub_3 = self.U6.split()[3].function_space
        Vc_3, new2old_3 = Vsub_3.collapse()
        h01 = fem.Function(Vc_3)
        h01.x.array[:] = self.U6.split()[3].x.array[new2old_3]
        b = h01.x.array

        disc = np.sqrt((a + c)**2 - 4.0 * (a * c - b * b))

        lam_min = 0.5 * ((a + c) - disc)
        lam_max = 0.5 * ((a + c) + disc)

        cells, cell_types, coords = dplot.vtk_mesh(V_plot)
        triangles = cells.reshape(-1, 4)[:, 1:4]
        tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

        if MPI.COMM_WORLD.rank == 0:
            fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

            contour0 = axs[0].tricontourf(tri, lam_min, levels=levels)
            contour1 = axs[1].tricontourf(tri, lam_max, levels=levels)

            cbar = fig.colorbar(contour1, ax=axs, location="right", shrink=0.9, pad=0.05)

            axs[0].set_xlabel("x")
            axs[1].set_xlabel("x")
            axs[0].set_ylabel("y")
            axs[1].set_ylabel("y")

            axs[0].set_title(r"$\lambda_{\min}(D_h^2 u_h)$")
            axs[1].set_title(r"$\lambda_{\max}(D_h^2 u_h)$")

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

    def visualize_histograms_target(self, x_rand, y_rand, func_1, func_2, x_rand_tra, y_rand_tra):

            N = len(x_rand)
            points_3d = np.zeros((N, 3), dtype=self.mesh.geometry.x.dtype)
            points_3d[:, 0] = x_rand
            points_3d[:, 1] = y_rand

            tdim = self.mesh.topology.dim
            bb_tree = geometry.bb_tree(self.mesh, tdim)

            candidates = geometry.compute_collisions_points(bb_tree, points_3d)

            colliding_cells = geometry.compute_colliding_cells(self.mesh, candidates, points_3d)

            points_on_proc = []
            cells = []
            valid_indices = []

            for i in range(points_3d.shape[0]):
                cell_ids = colliding_cells.links(i)
                if len(cell_ids) > 0:
                    points_on_proc.append(points_3d[i])
                    cells.append(cell_ids[0])      
                    valid_indices.append(i)

            points_on_proc = np.array(points_on_proc, dtype=self.mesh.geometry.x.dtype)
            cells = np.array(cells, dtype=np.int32)
            valid_indices = np.array(valid_indices, dtype=np.int32)

            vals1 = func_1.eval(points_on_proc, cells)    # shape (M, 1)
            vals2 = func_2.eval(points_on_proc, cells)    # shape (M, 1)

            Tx = np.full(N, np.nan)
            Ty = np.full(N, np.nan)
            Tx[valid_indices] = vals1[:, 0]
            Ty[valid_indices] = vals2[:, 0]

            mask = np.isfinite(Tx) & np.isfinite(Ty)
            Tx_valid = Tx[mask]
            Ty_valid = Ty[mask]

            bins = 80

            H1, _, _ = np.histogram2d(x_rand, y_rand, bins=bins)
            H2, _, _ = np.histogram2d(Tx_valid, Ty_valid, bins=bins)
            H3, _, _ = np.histogram2d(x_rand_tra, y_rand_tra, bins=bins)


            vmin = 0
            vmax = max(H1.max(), H2.max(), H3.max())

            fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)

            h1 = axes[0].hist2d(
                x_rand, y_rand,
                bins=bins,
                vmin=vmin,
                vmax=vmax,
            )
            axes[0].set_title("Source distribution")
            axes[0].set_xlabel("x")
            axes[0].set_ylabel("y")
            axes[0].set_aspect("equal")

            h2 = axes[1].hist2d(
                Tx_valid, Ty_valid,
                bins=bins,
                vmin=vmin,
                vmax=vmax,
            )
            axes[1].set_title("Transported distribution")
            axes[1].set_xlabel("x")
            axes[1].set_ylabel("y")
            axes[1].set_aspect("equal")



            h1 = axes[2].hist2d(
                x_rand_tra, y_rand_tra,
                bins=bins,
                vmin=vmin,
                vmax=vmax,
            )
            axes[2].set_title("Target distribution")
            axes[2].set_xlabel("x")
            axes[2].set_ylabel("y")
            axes[2].set_aspect("equal")

            fig.colorbar(h1[3], ax=axes, label="Frequency", location="right", shrink=0.9, pad=0.05)

            plt.show()



    def visualize_histograms(self, x_rand, y_rand, func_1, func_2):

        N = len(x_rand)
        points_3d = np.zeros((N, 3), dtype=self.mesh.geometry.x.dtype)
        points_3d[:, 0] = x_rand
        points_3d[:, 1] = y_rand

        tdim = self.mesh.topology.dim
        bb_tree = geometry.bb_tree(self.mesh, tdim)

        candidates = geometry.compute_collisions_points(bb_tree, points_3d)

        colliding_cells = geometry.compute_colliding_cells(self.mesh, candidates, points_3d)

        points_on_proc = []
        cells = []
        valid_indices = []

        for i in range(points_3d.shape[0]):
            cell_ids = colliding_cells.links(i)
            if len(cell_ids) > 0:
                points_on_proc.append(points_3d[i])
                cells.append(cell_ids[0])      
                valid_indices.append(i)

        points_on_proc = np.array(points_on_proc, dtype=self.mesh.geometry.x.dtype)
        cells = np.array(cells, dtype=np.int32)
        valid_indices = np.array(valid_indices, dtype=np.int32)

        vals1 = func_1.eval(points_on_proc, cells)    # shape (M, 1)
        vals2 = func_2.eval(points_on_proc, cells)    # shape (M, 1)

        Tx = np.full(N, np.nan)
        Ty = np.full(N, np.nan)
        Tx[valid_indices] = vals1[:, 0]
        Ty[valid_indices] = vals2[:, 0]

        mask = np.isfinite(Tx) & np.isfinite(Ty)
        Tx_valid = Tx[mask]
        Ty_valid = Ty[mask]

        bins = 80

        H1, xedges, yedges = np.histogram2d(x_rand, y_rand, bins=bins)
        H2, _, _ = np.histogram2d(Tx_valid, Ty_valid, bins=bins)

        vmin = 0
        vmax = max(H1.max(), H2.max())

        fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)

        h1 = axes[0].hist2d(
            x_rand, y_rand,
            bins=bins,
            vmin=vmin,
            vmax=vmax,
        )
        axes[0].set_title("Source distribution")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].set_aspect("equal")

        h2 = axes[1].hist2d(
            Tx_valid, Ty_valid,
            bins=bins,
            vmin=vmin,
            vmax=vmax,
        )
        axes[1].set_title("Transported distribution")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y")
        axes[1].set_aspect("equal")

        fig.colorbar(h1[3], ax=axes, label="Frequency", location="right", shrink=0.9, pad=0.05)

        plt.show()




    def plot_laguerre_cells_dual(self, Y):

        V = self.U6.split()[0].function_space
        Vc, new2old = V.collapse()
        u_h = fem.Function(Vc)
        u_h.x.array[:] = self.U6.split()[1].x.array[new2old]



        msh = self.mesh
        tdim = msh.topology.dim
        gdim = msh.geometry.dim

        Y = np.asarray(Y, dtype=np.float64)
        N_targets = Y.shape[0]

        dof_coords = Vc.tabulate_dof_coordinates()     
        x_dofs = dof_coords[:, :2]                     
        u_dofs = u_h.x.array                           

        ndof = x_dofs.shape[0]
        psi = np.empty(N_targets, dtype=np.float64)
        for i in range(N_targets):
            yi = Y[i]                     # (2,)
            dot_xy = x_dofs @ yi          # (ndof,)
            candidate = dot_xy - u_dofs
            psi[i] = np.max(candidate)

        psi -= np.min(psi)

        phi_dual = np.full_like(u_dofs, -np.inf)
        for i in range(N_targets):
            yi = Y[i]
            dot_xy = x_dofs @ yi               # (ndof,)
            candidate = dot_xy - psi[i]
            phi_dual = np.maximum(phi_dual, candidate)

        err_inf = np.max(np.abs(phi_dual - u_dofs))
        if MPI.COMM_WORLD.rank == 0:
            print(f"Max |phi_dual - u_h| at DOFs: {err_inf:.3e}")

        num_cells_local = msh.topology.index_map(tdim).size_local
        local_cells = np.arange(num_cells_local, dtype=np.int32)
        cell_midpoints = dmesh.compute_midpoints(msh, tdim, local_cells)  # (num_cells, geom_dim)

        cell_labels = np.zeros(num_cells_local, dtype=np.int32)
        for k, xk in enumerate(cell_midpoints):
            x2 = xk[:2]                           
            values_i = x2 @ Y.T - psi             
            cell_labels[k] = int(np.argmax(values_i))


        msh.topology.create_connectivity(tdim, tdim-1)
        msh.topology.create_connectivity(tdim-1, tdim)

        cell_to_facet = msh.topology.connectivity(tdim, tdim-1)
        facet_to_cell = msh.topology.connectivity(tdim-1, tdim)


        comm = MPI.COMM_WORLD
        if comm.rank == 0:
            coords = msh.geometry.x
            msh.topology.create_connectivity(tdim, 0)
            conn = msh.topology.connectivity(tdim, 0).array
            cells_tri = conn.reshape(-1, 3)

            plt.figure(figsize=(4.5, 4.5))
            plt.tripcolor(
                coords[:, 0],
                coords[:, 1],
                cells_tri,
                facecolors=cell_labels,
                shading="flat",
                cmap="tab20b",
            )

            for facet in range(facet_to_cell.num_nodes):
                cells_adj = facet_to_cell.links(facet)

                if len(cells_adj) == 2:
                    c1, c2 = cells_adj
                    if cell_labels[c1] != cell_labels[c2]:
                        facet_vertices = msh.topology.connectivity(tdim-1, 0).links(facet)
                        pts = coords[facet_vertices]

                        plt.plot(
                            pts[:, 0],
                            pts[:, 1],
                            color="black",
                            linewidth=1
                        )

            plt.scatter(Y[:, 0], Y[:, 1], c="black", marker="o", label="targets", linewidths=3)
            plt.xlim(0, 1)
            plt.ylim(0, 1)
            plt.gca().set_aspect("equal", adjustable="box")
            # plt.legend()
            plt.title("Laguerre cells")
            # plt.tight_layout()
            plt.show()

        return cell_labels, psi



    # class Parabolic_NVFEM_OT(NVFEM_OT):
    #     def __init__(self, mesh, inits, tau, u_ex, grad_u_ex, hess_u_ex,
    #                  distfunc=unitcircledist, f=None, deg=1,
    #                  max_it=100, tol=1e-14, penalty=1):
    #         super().__init__(mesh, inits, u_ex, grad_u_ex, hess_u_ex,
    #                          distfunc, f, deg, max_it, tol, penalty)
    #         self.tau = tau

    #     def assemble_functional(self):

    #         self.F0 = (
    #             (self.H00 * self.phi00 + grad(self.phi00)[0] * self.duhx) * dx
    #             + (self.H11 * self.phi11 + grad(self.phi11)[1] * self.duhy) * dx
    #             + (self.H01 * self.phi01 + grad(self.phi01)[1] * self.duhx) * dx
    #             - (self.phi00 * self.n[0]) * self.duhx * ds
    #             - (self.phi11 * self.n[1]) * self.duhy * ds
    #             - (self.phi01 * self.n[1]) * self.duhx * ds
    #             + ((grad(self.uh)[0] - self.duhx) * self.duhxt
    #                + (grad(self.uh)[1] - self.duhy) * self.duhyt) * dx
    #             + (self.penalty**2) * (self.dist_func(self.duhx, self.duhy) * self.vh) * ds
    #             + (self.uh
    #                - self.tau * ln(self.H00 * self.H11 - self.H01 * self.H01)
    #                + self.tau * ln(self.f(self.xx, self.duhx, self.duhy))) * self.vh * dx
    #             - self.uh_old * self.vh * dx
    #         )

    #         self.J00 = ufl.derivative(self.F0, self.U6)

    #         self.F0_form = fem.form(self.F0)
    #         self.J00_form = fem.form(self.J00)

    #     def assemble_spaces(self):
    #         self.Pk = element("Lagrange", self.cell, self.deg)
    #         self.mixed_el6 = mixed_element(
    #             [self.Pk, self.Pk, self.Pk, self.Pk, self.Pk, self.Pk]
    #         )  # uh, H00, H11, H01, duhx, duhy
    #         self.S6 = fem.functionspace(self.mesh, self.mixed_el6)

    #         # Unknowns/test functions
    #         self.U6 = fem.Function(self.S6, name="U6")
    #         self.V6 = ufl.TestFunction(self.S6)
    #         self.uh, self.H00, self.H11, self.H01, self.duhx, self.duhy = ufl.split(self.U6)
    #         self.vh, self.phi00, self.phi11, self.phi01, self.duhxt, self.duhyt = self.V6

    #         self.n = FacetNormal(self.mesh)

    #         # Initial condition for U6
    #         for i, gfun in enumerate(self.inits):
    #             self.U6.sub(i).interpolate(gfun)
    #         self.U6.x.scatter_forward()

    #         self.n6 = (
    #             self.S6.dofmap.index_map.size_local * self.S6.dofmap.index_map_bs
    #         )

    #     def newton_solver(self, linesearch):
    #         log.set_log_level(log.LogLevel.INFO)

    #         petsc_options = {
    #             "snes_type": "newtonls",
    #             "snes_linesearch_type": "bt",  # backtracking
    #             # "snes_monitor": None,
    #             # "snes_linesearch_monitor": None,
    #             "snes_rtol": 1e-08,
    #             "snes_atol": 1e-10,
    #             "snes_max_it": 20,
    #             "ksp_type": "gmres",
    #             "ksp_monitor": None,
    #             "pc_type": "lu",
    #         }

    #         problem = NonlinearProblem(
    #             self.F0,
    #             self.U6,
    #             J=self.J00,
    #             petsc_options=petsc_options,
    #             petsc_options_prefix="parabolic_nvfem_ot_",
    #         )

    #         snes = problem.solver

    #         for timestep in range(self.max_it):
    #             self.U6.x.array[:] = self.U6_old.x.array
    #             self.U6.x.scatter_forward()

    #             problem.solve()

    #             # Check SNES reason
    #             reason = snes.getConvergedReason()
    #             if self.rank == 0:
    #                 print(f"Time step {timestep}: SNES reason = {reason}")

    #             # Exit if SNES failed badly 
    #             if reason < 0 and reason != -5:
    #                 if self.rank == 0:
    #                     print(
    #                         f"Aborting: SNES failed at time step {timestep}, "
    #                         f"reason = {reason}"
    #                     )
    #                 break

    #             # Check for NaNs / Inf in the solution
    #             u_array = self.U6.x.array
    #             if not np.isfinite(u_array).all():
    #                 if self.rank == 0:
    #                     print(
    #                         f"Aborting: non-finite values in solution at "
    #                         f"time step {timestep}"
    #                     )
    #                 break

    #             diff_norm = np.linalg.norm(self.U6.x.array - self.U6_old.x.array)
    #             print("diff norm: ", diff_norm)
    #             if diff_norm < 1E-8:
    #                 break


    #             self.U6_old.x.array[:] = self.U6.x.array
    #             self.U6_old.x.scatter_forward()



    #         return reason


    #     def solve_OT(self, flag_assembly=True, linesearch = "basic"):
    #         if flag_assembly:
    #             self.assemble_spaces()

    #         # Previous time level solution
    #         self.U6_old = fem.Function(self.S6, name="U6_old")
    #         self.uh_old, self.H00_old, self.H11_old, self.H01_old, \
    #             self.duhx_old, self.duhy_old = ufl.split(self.U6_old)

    #         for i, gfun in enumerate(self.inits):
    #             self.U6_old.sub(i).interpolate(gfun)
    #         self.U6_old.x.scatter_forward()

    #         self.assemble_functional()

    #         flag = self.newton_solver(linesearch)

    #         return flag



