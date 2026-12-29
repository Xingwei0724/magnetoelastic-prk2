"""FeCoSiB film and an isotropic glass-like substrate. SI inputs."""
import numpy as np

MU0, MS, A = 1.25663706e-6, 1.5e6, 1.5e-11
GAMMA, ALPHA = 1.761e11, .005
KAPPA = 4.5e-5
S0 = MU0 * MS**2
TIME = (1 + ALPHA**2) / (GAMMA * MU0 * MS)
HS, SPAN, STRESS = 50.e-9, 16., 1.e11
EXCHANGE = 2*A / (S0 * HS**2)
# E, nu, density; the film uses the Lamé moduli of case 05.
MU, LAM = 54.e9, 172.e9
FILM = (MU*(3*LAM+2*MU)/(LAM+MU), LAM/(2*(LAM+MU)), 7900.)
BASE = (70.e9, .22, 2500.)
BIAS = 20.0


def field(hy):
    return np.array([BIAS, hy, 0.]) * 1.e-3/(MU0*MS)


def plane_stiffness(material):
    E, nu, _ = material
    return E/(1.-nu**2) * np.array([[1., nu], [nu, 1.]])


def invert(curvature, ratio):
    """Signed curvature in 1/m, film stress in Pa, +z toward the film."""
    qs, qf = plane_stiffness(BASE), plane_stiffness(FILM)
    stoney = HS/(6*ratio) * (qs @ curvature)
    laminate = HS/(6*ratio*(1+ratio)) * ((qs + ratio**3*qf) @ curvature)
    return stoney, laminate


def plate_reference(strain, ratio):
    """Free linear plate under uniform film eigenstrain, normal components."""
    qs, qf = plane_stiffness(BASE), plane_stiffness(FILM)
    r = ratio
    bend = 6*r*(1+r)*np.linalg.inv(qs + r**3*qf)
    stress = np.linalg.solve(np.linalg.inv(qf) + r*np.linalg.inv(qs) + .5*(1+r)*bend, -strain)
    return bend @ stress / HS, stress
