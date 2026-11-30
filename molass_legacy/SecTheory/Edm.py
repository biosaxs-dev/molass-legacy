"""
    SecTheory.Edm.py

    EDM - Equilibrium Dispersive Model

    based on the paper 2022, Jamil Ur Rehman,
        ANALYSIS OF EQUILIBRIUM DISPERSIVE MODEL
        OF LIQUID CHROMATOGRAPHY CONSIDERING
        A QUADRATIC-TYPE ADSORPTION ISOTHERM

    Copyright (c) 2023, SAXS Team, KEK-PF
"""
import numpy as np
from scipy.special import erfc
from scipy.optimize import minimize, basinhopping

class Edm:
    def __init__(self, z=30, L=30, a=1.5, b=0.5, u=1.2, e=0.4, Dz=0.02, cinit=0, c_inj=1.0, c0=0.0001, t_inj=1.0):
        """
        Parameters
        ----------
        a : float
            Henry coefficient = K_SEC × (Vp/V0), where K_SEC ∈ [0,1] is the
            Ogston partition coefficient and Vp/V0 is the pore-to-void volume ratio.
            For a fully accessible small molecule: a = 1 × (Vp/V0).
            Determined from peak retention (gam2 ≈ a for small c0).
        b : float
            Langmuir nonlinearity.  b < 0 → fronting (aggregation in SEC);
            b > 0 → tailing (secondary adsorption); b = 0 → linear isotherm.
            Note: b = 0 raises ZeroDivisionError in this class (lam = 0 -> U = 2/(lam*Pe) fails).
            The function ``edm_func`` (and molass.SEC.Models.EdmFunction.edm_curve) handles b = 0
            analytically; use that for b = 0.
        e : float
            Mobile-phase fraction of the *accessible* volume:
                e = V0 / (V0 + Vp)
            where V0 = interstitial void volume, Vp = pore volume.
            Solid bead volume is entirely outside the EDM mass balance.
            NOT the standard chromatographic total porosity ε_T = (V0+Vp)/V_column.
            The phase ratio F = (1-e)/e = Vp/V0 directly.
            Default e=0.4 → F=1.5.  In the 2D column simulation (ColumnSimulation.py,
            rs=0.0381, ~42 grains) the measured volumes give Vp/V0 ≈ 0.88 → e ≈ 0.53.
        u : float
            Mobile-phase velocity (column lengths per time unit).
        Dz : float
            Axial dispersion coefficient.
        c_inj : float
            Injected concentration.
        c0 : float
            Reference concentration for linearising the isotherm (keep small).
        """
        self.a = a
        self.b = b
        self.e = e
        self.Dz = Dz
        self.c_inj = c_inj
        self.F = F = (1 - e)/e      # phase ratio
        self.L = L
        self.x = z/L
        self.u = u
        self.Pe = Pe = L*u/Dz   # 

        denominator = (1 + b*c0)**3
        gam1 = (a * b**2 * c0**3) / denominator
        gam2 = (a + 3*a*b*c0) / denominator
        gam3 = (-a*b) / denominator
        self.R = R = 1 + gam2*F
        self.lam = lam = 2*F*gam3/R
        tau_inj = u*t_inj/L
        self.Beta = lam*Pe/2 * c_inj * tau_inj
        self.RPe = R*Pe

    def get_comp_params(self):
        return self.a, self.b, self.e, self.Dz, self.c_inj

    def __call__(self, t):
        x = self.x
        L = self.L
        u = self.u
        tau = u*t/L
        xi = x - tau/self.R
        Pe = self.Pe

        U = 2/(self.lam*Pe)
        RPe = self.RPe
        with np.errstate(divide='ignore', invalid='ignore'):
            V = xi**2/(4*tau/RPe)
            W = np.sqrt(np.pi*tau/RPe)
            Y = xi/(2*np.sqrt(tau/RPe))
            numerator = ( -U*np.exp(-V) + U*np.exp(self.Beta - V) )
            denominator = ( W*np.exp(self.Beta)* erfc(-Y) + W*erfc(Y) )
            ret_y = numerator / denominator
        ret_y[np.isnan(ret_y)] = 0
        return ret_y

NEGATIVE_PENALTY_SCALE = 1000

def guess_single_edm(x, y, init_params=None, debug=False):

    z = 30
    L = 30
    u = 0.5

    def objective(p):
        a, b, e, Dz, c_inj = p
        edm = Edm(z=z, L=L, a=a, b=b, u=u, e=e, Dz=Dz, c_inj=c_inj)
        y_ = edm(x)
        negative = NEGATIVE_PENALTY_SCALE*min(0, Dz)**2
        fv = np.sum((y_ - y)**2) + negative
        return fv

    if init_params is None:
        init_params = (1.5, -3.0, 0.4, 0.06, 0.5)

    ret = minimize(objective, init_params)
    a, b, e, Dz,c_inj = ret.x
    print("params=", (a, b, e, Dz, c_inj))
    # [1]  (1.5047442427375226, -2.627270376342513,  0.3861655349460303,  0.05006483813658697,  0.584771571520628)
    # [2]  (1.4479395094650214, -3.0295291424530553, 0.25816194967491296, 0.011396843248255373, 0.052114693543924236)
    edm = Edm(z=z, L=L, a=a, b=b, u=u, e=e, Dz=Dz, c_inj=c_inj)

    if debug:
        import molass_legacy.KekLib.DebugPlot as plt
        with plt.Dp():
            fig, ax = plt.subplots()
            ax.plot(x, y, label="data")
            ax.plot(x, edm(x), label="model")
            ax.legend()
            fig.tight_layout()
            plt.show()

    return edm

def guess_multiple_edms(x, y, num_components, debug=False):
    models = []
    y_ = y.copy()
    for k in range(num_components):
        edm = guess_single_edm(x, y_, debug=debug)
        models.append(edm)
        if len(models) == num_components:
            break

        cy = edm(x)
        y_ -= cy
    return models

def edm_func(t, u, a, b, e, Dz, c_inj, cinit=0, c0=0.0001, t_inj=1.0, L=30, z=30):
    # Linear isotherm limit: b=0 → lam=0 → ZeroDivisionError in the main formula.
    # Handled analytically: as lam→0, U*Beta → c_inj*tau_inj and exp(Beta)→1,
    # so the formula reduces to a Gaussian (advection-dispersion with linear isotherm).
    if abs(b) < 1e-9:
        _F = (1 - e)/e
        _x = z/L
        _R = 1 + a*_F
        _RPe = _R*L*u/Dz
        _tau_inj = u*t_inj/L
        _tau = u*np.asarray(t, dtype=float)/L
        _xi = _x - _tau/_R
        ret_y = np.zeros(np.shape(_tau))
        with np.errstate(divide='ignore', invalid='ignore'):
            # Only the points the injection has reached the outlet at (tau/RPe > 0): the formula is NaN there and
            # 0 elsewhere, and evaluating exp(-V) before the injection overflowed (RuntimeWarning, molass-legacy#105),
            # as in the nonlinear branch below (molass-library#341).
            valid = _tau/_RPe > 0
            _tau_ = _tau[valid]
            _V = _xi[valid]**2 * _RPe / (4*_tau_)
            _W = np.sqrt(np.pi*_tau_/_RPe)
            ret_y[valid] = c_inj * _tau_inj * np.exp(-_V) / (2*_W)
        ret_y[np.isnan(ret_y)] = 0
        return ret_y
    F = (1 - e)/e      # phase ratio
    x = z/L
    Pe = L*u/Dz   # 

    denominator = (1 + b*c0)**3
    gam2 = (a + 3*a*b*c0) / denominator
    gam3 = (-a*b) / denominator
    R = 1 + gam2*F
    lam = 2*F*gam3/R
    tau_inj = u*t_inj/L
    Beta = lam*Pe/2 * c_inj * tau_inj
    RPe = R*Pe

    tau = u*t/L
    xi = x - tau/R

    U = 2/(lam*Pe)
    ret_y = np.zeros(np.shape(tau))
    with np.errstate(divide='ignore', invalid='ignore'):
        # The formula below is NaN (or 0/0) where tau/RPe <= 0, i.e. before the injection
        # reaches the outlet, and that is replaced by 0 at the end. Skipping those points
        # avoids the overflow of exp(-V) they would otherwise raise as RuntimeWarning.
        valid = tau/RPe > 0
        tau_ = tau[valid]
        xi_ = xi[valid]
        V = xi_**2/(4*tau_/RPe)
        W = np.sqrt(np.pi*tau_/RPe)
        Y = xi_/(2*np.sqrt(tau_/RPe))
        # numer = U*( -np.exp(-V) + np.exp(Beta - V) )
        # denom = W*( np.exp(Beta)* erfc(-Y) + erfc(Y) )
        expB = np.exp(Beta)
        numer = U*(expB - 1)*np.exp(-V)
        denom = W*( expB * erfc(-Y) + erfc(Y) )
        ret_y[valid] = numer / denom
    ret_y[np.isnan(ret_y)] = 0
    return ret_y
