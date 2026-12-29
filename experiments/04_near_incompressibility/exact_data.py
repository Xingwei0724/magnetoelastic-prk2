"""Exact manufactured fields and their compatible initial magnetization."""
import numpy as np
import ufl


def m0(x):
    return np.vstack((np.ones_like(x[0]), np.zeros_like(x[0]), np.zeros_like(x[0])))


def deviatoric(tensor):
    return tensor - ufl.tr(tensor)*ufl.Identity(3)/3


def exact_fields(domain, time_value, model):
    """Return the exact fields and sources for parameters supplied by comparison.py."""
    x, y, z = ufl.SpatialCoordinate(domain)
    t = ufl.variable(time_value)
    omega, mu, lam, kappa = model.omega, model.mu, model.lam, model.kappa
    m = ufl.as_vector((ufl.cos(omega*t), ufl.sin(omega*t), 0.0))
    B = 64*x*(1-x)*y*(1-y)*z*(1-z)
    direction = ufl.as_vector((1.0, 2.0, 3.0))/np.sqrt(14)
    u_sol = model.shear_amplitude*(ufl.cos(omega*t)-ufl.sin(omega*t)/3)*ufl.cross(ufl.grad(B*B), direction)
    u_vol = 0.10*(ufl.sin(omega*t)+0.5*ufl.cos(omega*t))*B * ufl.as_vector(
        ((1+x)/2, (1+2*y)/3, (1+3*z)/4))
    D = 2*mu + 3*lam
    u = u_sol + u_vol/D
    v = ufl.diff(u, t)
    u_tt = -omega**2*u
    pressure = ufl.div(u_vol)/3
    sigma = 2*mu*(deviatoric(ufl.sym(ufl.grad(u_sol)))-model.magnetostrain(m))
    sigma += (2*mu/D)*deviatoric(ufl.sym(ufl.grad(u_vol))) + pressure*ufl.Identity(3)
    m_t = ufl.diff(m, t)
    h_me = 2*kappa*deviatoric(sigma)*m
    h_a = (model.alpha*m_t + ufl.cross(m, m_t))/(1+model.alpha**2)
    h_a -= model.A_ex*ufl.div(ufl.grad(m)) + h_me
    strain = ufl.sym(ufl.grad(u))
    static_body_force = -ufl.div(sigma)
    return {"m": m, "m_t": m_t, "u": u, "v": v, "u_tt": u_tt, "u_sol": u_sol,
            "sigma": sigma, "pressure": pressure, "h_me": h_me,
            "strain": strain, "elastic_strain": strain-model.magnetostrain(m),
            "static_body_force": static_body_force,
            "body_force": static_body_force + model.eta*u_tt, "applied_field": h_a}
