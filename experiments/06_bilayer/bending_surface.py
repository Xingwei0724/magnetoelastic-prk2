"""Sample Hu displacement traces on the surfaces and the midplane of the film."""
import numpy as np
import initial_data as p
from bilayer import mesh, MPI, create_hu_k2_function_space


def sample(b, du, *, include_midplane=False):
    # Recreate the serial cell ordering without changing the archived solver.
    n, ns, nf = b.n, b.ns, b.nf
    dom = mesh.create_box(MPI.COMM_SELF, [np.zeros(3), np.array([p.SPAN, p.SPAN, float(ns+nf)])],
                          [n, n, ns+nf], cell_type=mesh.CellType.hexahedron)
    corners = dom.geometry.x[dom.geometry.dofmap[:, 0]]
    cells = np.rint(corners*[n/p.SPAN, n/p.SPAN, 1]).astype(int)
    element = create_hu_k2_function_space(dom).ufl_element().sub_elements[-1].basix_element
    values = du.reshape(len(cells), -1)
    local = np.linspace(0., 1., 9)
    xx, yy = np.meshgrid(local, local)
    yz = np.stack((xx.ravel(), yy.ravel()), axis=1)
    fields = []
    levels = [(0, 0.), (ns, 0.), (ns+nf-1, 1.)]
    if include_midplane:
        k = ns+nf//2
        # Average the two displacement traces on an internal midplane face.
        levels.extend([(k,.5)] if nf%2 else [(k-1,1.), (k,0.)])
    for k, face in levels:
        pts = np.column_stack((yz, np.full(len(yz), face)))
        basis = element.tabulate(0, pts)[0, :, :, 2]
        block = np.zeros((8*n+1, 8*n+1))
        count = np.zeros_like(block)
        for c in np.flatnonzero(cells[:, 2] == k):
            i, j = 8*cells[c, :2]
            block[j:j+9, i:i+9] += (basis@values[c]).reshape(9, 9)
            count[j:j+9, i:i+9] += 1
        if count.min() < 1:
            raise ValueError("Incomplete display mesh")
        fields.append(block/count * p.HS*1.e12)
    if include_midplane and nf%2 == 0:
        fields[3:] = [(fields[3]+fields[4])*.5]
    return np.array(fields)


def sample_midplanes(out, mesh_size=(16,6,2)):
    """Evaluate the Hu field at the Q1 magnetization sampling locations."""
    from types import SimpleNamespace
    from check_loading_rate import FIGURE_RISE_TIMES
    b = SimpleNamespace(n=mesh_size[0], ns=mesh_size[1], nf=mesh_size[2])
    for tr in FIGURE_RISE_TIMES:
        for elapsed in (0,800):
            with np.load(out/f"shape_{tr}_{elapsed}.npz") as snap:
                assert snap["t_ps"] == tr+elapsed
                u = sample(b, snap["du"], include_midplane=True)
                np.testing.assert_allclose(u[:3],snap["uz_pm"],atol=1.e-9,rtol=0.)
                np.testing.assert_allclose(snap["x_nm"],np.linspace(-400,400,8*b.n+1))
                np.savez_compressed(out/f"midplane_{tr}_{elapsed}.npz",
                                    uz_pm=u[-1], t_ps=snap["t_ps"], du=snap["du"])
                print(tr,elapsed,"midplane range (pm)",u[-1].min(),u[-1].max())
