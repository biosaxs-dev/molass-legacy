"""
    EdmParams.py — parameter class for EDM (constrained/shared-column, G2020)

    Parameter layout (all but colparams inside split_params):
        xr_params       : (nc × 3)  — [a_k, b_k, c_inj_k]  per component
        xr_baseparams   : num_baseparams
        rg_params       : nc
        mapping         : (a_mp, b_mp)
        uv_params       : nc
        uv_baseparams   : 5 + num_baseparams
        mappable_range  : (c, d)
    Appended at the end (outside split_params):
        edm_colparams   : [t0_sh, u_sh, e_sh, Dz_sh]   (4 values)

    Copyright (c) 2024-2025, SAXS Team, KEK-PF
"""
import logging
import numpy as np
from .BaselineParams import get_num_baseparams
from molass_legacy._MOLASS.SerialSettings import get_setting
from molass_legacy.Models.RateTheory.EDM import edm_impl, MIN_C_INJ, MAX_C_INJ
from molass_legacy.Optimizer.BasicOptimizer import AVOID_VANISHING_RATIO

NUM_COL_PARAMS = 4       # t0_sh, u_sh, e_sh, Dz_sh
NUM_ELEMENT_PARAMS = 3   # a, b, c_inj  per component
A_UPPER = 5.0            # default upper bound of a (K_SEC); raised to follow a larger start (get_xr_per_comp_bounds)


class EdmParams:
    """Parameter type for EDM rigorous optimisation (constrained/shared-column, G2020).

    The four column parameters (t0, u, e, Dz) are shared across all
    components; only the per-component physical parameters (a = K_SEC, b, c_inj)
    are free per component.

    .. note:: n_components includes the baseline component;
              biological component count = n_components - 1.
    """

    def __init__(self, n_components):
        self.logger = logging.getLogger(__name__)
        self.n_components = n_components
        self.num_baseparams = get_num_baseparams()
        self.integral_baseline = self.num_baseparams == 3

        nc = n_components - 1

        self.pos = []
        self.pos.append(0)                          # [0] xr_params start
        sep = nc * NUM_ELEMENT_PARAMS
        self.pos.append(sep)                        # [1] xr_baseparams start
        sep += self.num_baseparams
        self.pos.append(sep)                        # [2] rg_params start
        sep += nc
        self.pos.append(sep)                        # [3] mapping start
        sep += 2
        self.pos.append(sep)                        # [4] uv_params start
        sep += nc
        self.pos.append(sep)                        # [5] uv_baseparams start
        sep += 5 + self.num_baseparams
        self.pos.append(sep)                        # [6] mappable_range start
        sep += 2
        self.pos.append(sep)                        # [7] end (excl. colparams)

        self.num_params = sep
        self.logger.info("EdmParams pos=%s", str(self.pos))

    def __str__(self):
        return "EdmParams(nc=%d)" % (self.n_components)

    def get_model_name(self):
        return 'EDM'

    def set_x(self, x):
        self.x = x

    # ------------------------------------------------------------------
    # parameter splitting
    # ------------------------------------------------------------------

    def split_params(self, n, params):
        if self.num_params != len(params):
            raise ValueError(
                "len(params)=%d != %d (expected for %d components)"
                % (len(params), self.num_params, n)
            )
        nc = self.n_components - 1
        ret_params = []
        for k, (p, q) in enumerate(zip(self.pos[:-1], self.pos[1:])):
            if k == 0:
                chunk = params[p:q].reshape((nc, NUM_ELEMENT_PARAMS))
            else:
                chunk = params[p:q]
            ret_params.append(chunk)
        return ret_params

    def split_params_simple(self, params):
        """Split full parameter vector.

        Returns
        -------
        list of 8 elements:
            [xr_params (nc×3), xr_baseparams, rg_params, mapping,
             uv_params, uv_baseparams, mappable_range, edm_colparams]
        """
        decomp_params = params[:-NUM_COL_PARAMS]
        edm_colparams = params[-NUM_COL_PARAMS:]
        self.separate_params = (
            self.split_params(self.n_components, decomp_params) + [edm_colparams]
        )
        return self.separate_params

    def split_as_unified_params(self, params, **kwargs):
        raise NotImplementedError("EdmParams.split_as_unified_params is not supported")

    # ------------------------------------------------------------------
    # bounds
    # ------------------------------------------------------------------

    def get_xr_per_comp_bounds(self, xr_params_abc):
        """Return per-component bounds: [(a_lo, a_hi), (b_lo, b_hi), (c_inj_lo, c_inj_hi)] × nc.

        Bounds mirror EdmOptimizer.py conventions, but must be finite (BasicOptimizer
        converts them to a numpy array for parameter scaling):
        - a  (K_SEC): lower-bounded at near-zero; upper cap 5.0 is well above the
          physically expected range [0, 1] and above observed values (e.g. a ≈ 1.63), but
          the start of a data set can have a much larger a (e.g. 110 and 163 for OAGI_INTERPARTICLE):
          the cap then follows the start (3 x its largest a, fixed at the first call) so that the
          start is inside the bounds (molass-library#475: scipy clipped such a start to a = 5).
        - b: wide symmetric range that comfortably covers extreme values (e.g. b ≈ -30)
          that arise when L-BFGS-B finds flexible asymmetric curve shapes.
        - c_inj: between a fraction (AVOID_VANISHING_RATIO) of the largest c_inj of the start and twice that largest value, capped by
          MIN_C_INJ / MAX_C_INJ. A component whose start lies outside these (a c_inj of 9.4 above the cap 5.0 for OAGI_INTERPARTICLE, or 0.05
          below the floor of a start with a component 50 times larger) gets a bound around its own start (0.5 x and 2 x, fixed at the first call and
          never narrowed again) so that the start is inside the bounds (molass-library#477: scipy clipped such a start into the bounds, which is another model).
        """
        c_inj_max = np.max(xr_params_abc[:, 2])       # c_inj is column 2
        c_inj_min = c_inj_max * AVOID_VANISHING_RATIO
        # fronting_flags (molass-library#350): one bool per component, set by the library from the quick EGH
        # fit. b < 0 gives a fronting peak (b > 0 a tailing one): only a component flagged True may use it,
        # the others get b >= 0; with no flags every component keeps the wide range (the former behavior).
        fronting_flags = getattr(self, 'fronting_flags', None)
        a_upper = getattr(self, '_a_upper', None)
        if a_upper is None or np.max(xr_params_abc[:, 0]) > a_upper:
            a_upper = self._a_upper = max(A_UPPER, 3.0 * float(np.max(xr_params_abc[:, 0])))
        c_inj_lo, c_inj_hi = max(MIN_C_INJ, c_inj_min), min(MAX_C_INJ, c_inj_max * 2)
        widened = self.__dict__.setdefault('_c_inj_widened', {})
        bounds = []
        for k, (a_k, b_k, c_inj_k) in enumerate(xr_params_abc):
            bounds.append((0.0001, a_upper))                    # a  (K_SEC; finite upper for BasicOptimizer)
            if fronting_flags is not None and k < len(fronting_flags) and not fronting_flags[k]:
                bounds.append((0.0, 50.0))                      # b  (no fronting)
            else:
                bounds.append((-50.0, 50.0))                    # b  (wide; covers fitted ≈ ±31)
            if k in widened:
                if c_inj_k < widened[k][0] or c_inj_k > widened[k][1]:   # a later x outside what was fixed: grow, never shrink
                    widened[k] = (min(widened[k][0], max(MIN_C_INJ, 0.5 * c_inj_k)), max(widened[k][1], 2.0 * c_inj_k))
            elif c_inj_k < c_inj_lo or c_inj_k > c_inj_hi:      # the start is outside the usual bounds: they follow it (molass-library#477)
                widened[k] = (max(MIN_C_INJ, 0.5 * c_inj_k), 2.0 * c_inj_k)
            lo_k, hi_k = c_inj_lo, c_inj_hi
            if k in widened:
                lo_k, hi_k = min(lo_k, widened[k][0]), max(hi_k, widened[k][1])
            bounds.append((lo_k, hi_k))                         # c_inj
        return bounds

    def get_edm_col_bounds(self, edm_colparams):
        """Return bounds for the 4 shared column parameters."""
        t0, u, e, Dz = edm_colparams
        return [
            (-500.0, 1000.0),      # t0_sh
            (0.00001, 50.0),       # u_sh
            (0.001, 1.0),          # e_sh
            (0.001, 40.0),         # Dz_sh
        ]

    def get_param_bounds(self, params):
        """Return one (lo, hi) pair for every element of params."""
        (init_xr_params_abc, init_xr_baseparams, init_rgs, init_mapping,
         init_uv_params, init_uv_baseparams, init_mappable_range,
         init_edm_colparams) = self.split_params_simple(params)

        m_allow = 100

        xr_bounds = self.get_xr_per_comp_bounds(init_xr_params_abc)

        # XR baseline
        for k, v in enumerate(init_xr_baseparams):
            v_allow = max(0.1, abs(v)) * 0.2
            if self.integral_baseline and k == 2:
                bounds = (max(0, v - v_allow), v + v_allow)
            else:
                bounds = (v - v_allow, v + v_allow)
            xr_bounds.append(bounds)

        rg_bounds = [(rg * 0.5, rg * 2) for rg in init_rgs]

        a_mp, b_mp = init_mapping
        mapping_bounds = [(a_mp * 0.8, a_mp * 1.2), (-m_allow, m_allow)]

        uv_h_max = np.max(init_uv_params)
        uv_h_min = uv_h_max * AVOID_VANISHING_RATIO
        uv_bounds = [(uv_h_min, uv_h_max * 2) for _ in init_uv_params]
        for k, v in enumerate(init_uv_baseparams):
            v_allow = max(0.1, abs(v)) * 0.2
            if self.integral_baseline and k == 7:
                bounds = (max(0, v - v_allow), v + v_allow)
            else:
                bounds = (v - v_allow, v + v_allow)
            uv_bounds.append(bounds)

        f, t = init_mappable_range
        dx = (t - f) * 0.1
        range_bounds = [(f - dx, f + dx), (t - dx, t + dx)]

        col_bounds = self.get_edm_col_bounds(init_edm_colparams)

        all_bounds = (
            xr_bounds + rg_bounds + mapping_bounds + uv_bounds
            + range_bounds + col_bounds
        )
        self.bounds_lengths = [
            len(b) for b in [xr_bounds, rg_bounds, mapping_bounds,
                              uv_bounds, range_bounds, col_bounds]
        ]
        self.logger.info("bounds_lengths=%s", str(self.bounds_lengths))
        return all_bounds

    def split_bounds(self, bounds):
        separate_bounds = []
        offset = 0
        for k, length in enumerate(self.bounds_lengths):
            next_offset = offset + length
            sep_bounds = bounds[offset:next_offset]
            if k == 0:
                # reshape xr_bounds to (nc, 3) for clarity
                nc = self.n_components - 1
                sep_bounds = [
                    sep_bounds[i * NUM_ELEMENT_PARAMS: (i + 1) * NUM_ELEMENT_PARAMS]
                    for i in range(nc)
                ]
            separate_bounds.append(sep_bounds)
            offset = next_offset
        return separate_bounds

    def update_bounds_hook(self, masked_init_params):
        pass   # nothing to do

    def make_bounds_mask(self):
        total = self.num_params + NUM_COL_PARAMS
        bounds_mask = np.zeros(total, dtype=bool)
        nc = self.n_components - 1
        bounds_mask[0: nc * NUM_ELEMENT_PARAMS] = True   # xr_params (a, b, c_inj)
        if self.integral_baseline:
            sep = nc * NUM_ELEMENT_PARAMS + self.num_baseparams
            bounds_mask[sep - 1] = True                  # xr baseline fouling
            bounds_mask[self.pos[6] - 1] = True          # uv baseline fouling
        # mask the 4 shared column params at the very end
        bounds_mask[-NUM_COL_PARAMS:] = True
        return bounds_mask

    # ------------------------------------------------------------------
    # index helpers
    # ------------------------------------------------------------------

    def get_rg_start_index(self):
        return self.pos[2]

    def get_mr_start_index(self):
        return self.pos[6]

    # ------------------------------------------------------------------
    # parameter names (for GUI / logging)
    # ------------------------------------------------------------------

    def get_parameter_names(self):
        nc = self.n_components - 1
        xr_names = []
        for k in range(nc):
            xr_names += [f"$a_{k}$", f"$b_{k}$", f"c_inj_{k}"]

        rg_names = [f"$R_{{g{k}}}$" for k in range(nc)]
        mapping_names = ["$mp_a$", "$mp_b$"]
        uv_names = [f"$uh_{k}$" for k in range(nc)]
        uv_base = ["$L$", "$x_0$", "$k$", "$b$", "$s_1$", "$s_2$", "$diffratio$"]
        if self.num_baseparams == 3:
            uv_base += ["$ub_r$"]
        xr_base = ["$xb_a$", "$xb_b$"]
        if self.num_baseparams == 3:
            xr_base += ["$xb_r$"]
        mr_names = ["$mr_a$", "$mr_b$"]
        col_names = ["$t0_{sh}$", "$u_{sh}$", "$e_{sh}$", "$Dz_{sh}$"]
        return np.array(
            xr_names + xr_base + rg_names + mapping_names
            + uv_names + uv_base + mr_names + col_names
        )

    # ------------------------------------------------------------------
    # peak positions (used by SEC conformance checks)
    # ------------------------------------------------------------------

    def get_peak_pos_array_list(self, x_array):
        nc = self.n_components - 1
        x = self.x
        pos_array_list = []
        for params in x_array:
            xr_params_abc = params[: nc * NUM_ELEMENT_PARAMS].reshape((nc, NUM_ELEMENT_PARAMS))
            edm_colparams = params[-NUM_COL_PARAMS:]
            t0_sh, u_sh, e_sh, Dz_sh = edm_colparams
            pos = []
            for a_k, b_k, c_inj_k in xr_params_abc:
                cy = edm_impl(x, t0_sh, u_sh, a_k, b_k, e_sh, Dz_sh, c_inj_k)
                cy = np.nan_to_num(cy, nan=0.0, posinf=0.0, neginf=0.0)
                j = np.argmax(cy)
                pos.append(x[j])
            pos_array_list.append(pos)
        return np.array(pos_array_list).T

    # ------------------------------------------------------------------
    # GUI stubs (not needed for in-process optimisation)
    # ------------------------------------------------------------------

    def get_estimator(self, editor, developing=False, debug=False):
        if debug:
            from importlib import reload
            import molass_legacy.Estimators.EdmEstimator
            reload(molass_legacy.Estimators.EdmEstimator)
        from molass_legacy.Estimators.EdmEstimator import EdmEstimator
        return EdmEstimator(editor, self.n_components)

    def get_adjuster(self, debug=True):
        from .StcAdjuster import StcAdjuster
        return StcAdjuster()

    def get_params_sheet(self, parent, params, dsets, optimizer, debug=True):
        if debug:
            from importlib import reload
            import molass_legacy.ModelParams.EdmParamsSheet
            reload(molass_legacy.ModelParams.EdmParamsSheet)
        from .EdmParamsSheet import EdmParamsSheet
        return EdmParamsSheet(parent, params, dsets, optimizer)

    def get_paramslider_info(self, devel=True):
        if devel:
            from importlib import reload
            import molass_legacy.ModelParams.EdmSliderInfo
            reload(molass_legacy.ModelParams.EdmSliderInfo)
        from .EdmSliderInfo import EdmSliderInfo
        nc = self.n_components - 1
        return EdmSliderInfo(nc=nc)

    def get_trans_indeces(self):
        raise NotImplementedError("EdmParams.get_trans_indeces is not supported (use_K=False)")
