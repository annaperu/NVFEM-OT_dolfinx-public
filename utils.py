import numpy as np
from mpi4py import MPI

import dolfinx
from dolfinx import mesh as dmesh


import ufl
from ufl import conditional, ge, le, sqrt, dot, as_vector, Constant


from dolfinx.io import gmsh as gmshio
import gmsh

from scipy.special import erf, erfinv
import dolfinx.plot as dplot

import matplotlib.tri as mtri
import matplotlib.pyplot as plt
from dolfinx import mesh as mh



def create_unit_square_mesh(comm, n=32, x0 = 0, x1 = 1, y0 = 0, y1 = 1, cell_type=dmesh.CellType.triangle):
    return dmesh.create_rectangle(comm, [[x0, y0], [x1, y1]], [n, n],
                                  cell_type=cell_type)


def create_unit_circle_mesh(comm, rank, radius=1.0, lc=0.1, mesh_order=1):
    gmsh.initialize()
    gmsh.model.add("circle")

    circle = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, radius, radius)
    gmsh.model.occ.synchronize()

    gmsh.model.addPhysicalGroup(2, [circle], 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)

    gmsh.model.mesh.generate(2)

    if mesh_order > 1:
        gmsh.model.mesh.setOrder(mesh_order)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.model.mesh.optimize("Netgen")

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, rank, gdim=2)
    gmsh.finalize()

    mesh = mesh_data.mesh
    cell_tags = mesh_data.cell_tags
    facet_tags = mesh_data.facet_tags

    return mesh, cell_tags, facet_tags



## distance functions 

def unitcircledist(u, v):
    return u**2 + v**2 - 1.0

def ovaldist(u,v, a = 2, b = 0.5):
    return u**2/(a**2)+(v**2)/(b**2)-1.0

def smooth_abs(a, eps):
    return sqrt(a*a + eps*eps)

def smooth_max(a, b, eps):
    return 0.5*(a + b + smooth_abs(a - b, eps))

def rectdist(x, y, x0=0.0, x1=1.0, y0=0.0, y1=1.0, eps=1e-12):
    t1 = x0 - x
    t2 = x  - x1
    t3 = y0 - y
    t4 = y  - y1
    m1 = smooth_max(t1, t2, eps)
    m2 = smooth_max(t3, t4, eps)
    return smooth_max(m1, m2, eps)

def polygondist(x, y, vertices, eps=1e-8):
    p = as_vector((x, y))
    n = len(vertices)

    area2 = sum(vertices[i][0]*vertices[(i+1)%n][1] -
                vertices[(i+1)%n][0]*vertices[i][1] for i in range(n))
    ccw = area2 > 0

    vi = as_vector(vertices[0])
    vj = as_vector(vertices[1])
    edge = vj - vi
    normal = as_vector((edge[1], -edge[0]))
    normal = normal / sqrt(dot(normal, normal))
    if not ccw:
        normal = -normal
    accum = dot(normal, p - vi)

    for i in range(1, n):
        vi = as_vector(vertices[i])
        vj = as_vector(vertices[(i + 1) % n])
        edge = vj - vi
        normal = as_vector((edge[1], -edge[0]))
        normal = normal / sqrt(dot(normal, normal))
        if not ccw:
            normal = -normal
        d = dot(normal, p - vi)
        accum = smooth_max(accum, d, eps)

    return accum




def q(z):
    return ((-1/(8*np.pi))*z**2 + 1/(256*np.pi**3) + 1/(32*np.pi)) * ufl.cos(8*np.pi*z) \
           + (1/(32*np.pi**2))*z*ufl.sin(8*np.pi*z)

def dq(z):
    return (z**2 - 1/4) * ufl.sin(8*np.pi*z)

def ddq(z):
    return 2*z*ufl.sin(8*np.pi*z) + 8*np.pi*(z**2 - 1/4)*ufl.cos(8*np.pi*z)


def qq(z):
    return ((-1/(8*np.pi))*z**2 + 1/(256*np.pi**3) + 1/(32*np.pi)) * np.cos(8*np.pi*z) \
           + (1/(32*np.pi**2))*z*np.sin(8*np.pi*z)

def dqq(z):
    return (z**2 - 1/4) * np.sin(8*np.pi*z)

def ddqq(z):
    return 2*z*np.sin(8*np.pi*z) + 8*np.pi*(z**2 - 1/4)*np.cos(8*np.pi*z)



def visualize_mesh_from_mesh(mesh):
    tdim = mesh.topology.dim


    cells, cell_types, coords = dplot.vtk_mesh(mesh, tdim)

    if cells.ndim == 1:
        triangles = cells.reshape(-1, 4)[:, 1:4]
    else:
        if cells.shape[1] == 4:
            triangles = cells[:, 1:4]
        elif cells.shape[1] == 3:
            triangles = cells
        else:
            raise ValueError(f"Unexpected cell shape {cells.shape}")

    tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

    if MPI.COMM_WORLD.rank == 0:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.triplot(tri, linewidth=0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Mesh")
        plt.tight_layout()
        plt.show()




def sample_gaussian_mixture_unit_square(vertices, weights, sigma, M):
    n = len(vertices)
    samples = []

    while len(samples) < M:
        batch_size = max(2 * (M - len(samples)), 1000)

        component_ids = np.random.choice(
            n,
            size=batch_size,
            p=weights
        )

        noise = sigma * np.random.randn(batch_size, 2)

        batch = vertices[component_ids] + noise

        mask = (
            (batch[:, 0] >= 0.0) & (batch[:, 0] <= 1.0) &
            (batch[:, 1] >= 0.0) & (batch[:, 1] <= 1.0)
        )

        accepted = batch[mask]
        samples.extend(accepted.tolist())

    return np.array(samples[:M])
