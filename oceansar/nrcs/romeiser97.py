
import numpy as np
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d
from scipy.special import roots_hermitenorm

from oceansar import spec
from oceansar import spread
from oceansar.spec.kudry_stereoid import KUDRY_STEREOID, kudry_bragg_spectrum
from oceansar.nrcs.unresolved_tilt import (
    RIM_TILT_CUTOFF_RATIO, projected_slope_rms, unresolved_slope_covariance,
)

from oceansar import constants as const
import numexpr as ne
from numba import njit


_TILT_NODES, _TILT_WEIGHTS = roots_hermitenorm(21)
_TILT_WEIGHTS /= np.sqrt(2*np.pi)


@njit(inline='always')
def _lut_cell(value, origin, inverse_step, size):
    if size == 1:
        return 0, 0., 1
    index = min(max(0., (value-origin)*inverse_step), size-1.)
    lower = min(int(index), size-2)
    return lower, index-lower, 2


@njit
def _linear_lut(table, incidence, azimuth, transverse, parallel, origin, inverse_steps, n_fields):
    """Interpolate all requested fields together to reuse the corner weights."""
    ny, nx = parallel.shape
    values = np.zeros((n_fields, ny, nx))
    for y in range(ny):
        for x in range(nx):
            i0, fi, ni = _lut_cell(incidence[y, x], origin[0], inverse_steps[0], table.shape[0])
            a0, fa, na = _lut_cell(azimuth[y, x], origin[1], inverse_steps[1], table.shape[1])
            t0, ft, _ = _lut_cell(transverse[y, x], origin[2], inverse_steps[2], table.shape[2])
            p0, fp, _ = _lut_cell(parallel[y, x], origin[3], inverse_steps[3], table.shape[3])
            for i in range(ni):
                wi = fi if i else 1.-fi
                for a in range(na):
                    wa = fa if a else 1.-fa
                    for t in range(2):
                        wt = ft if t else 1.-ft
                        weight = wi*wa*wt
                        for field in range(n_fields):
                            low = table[i0+i, a0+a, t0+t, p0, field]
                            high = table[i0+i, a0+a, t0+t, p0+1, field]
                            values[field, y, x] += weight*((1.-fp)*low+fp*high)
    return values


class RCSRomeiser97():
    """ Bragg scattering model (R. Romeiser '97)

        This function returns RCS using the model described in the paper titled:
        "An improved composite surface model for the radar backscattering cross
        section of the ocean surface", R. Romeiser and W. Alpers (1997)

        :param k0: Radar wave number
        :param inc_angle: Nominal incidence angle
        :param pol: Polarization ('vv', 'hh')
        :param dx: Surface facets X size
        :param dy: Surface facets Y size
        :param wind_U: Wind speed (U_10)
        :param wind_dir: Wind blowing direction (rad)
        :param wind_fetch: Wind fetch
        :param sw_spec_func: Omnidirectional spectrum function
        :param sw_spread_func: Spreading function
        :param d: Existing dimensionless Bragg/specular filter threshold
        :param numba: use to fly with numba defaults to True
        :param rmss_x: RMS slope in x direction
        :param rmss_y: RMS slope in y direction
        :params az_span: range of a azimuth angles (ground projected) for LUT
        :param use_lut: Precompute a lookup table to accelerate evaluation
        :param unresolved_tilt: Average Bragg power over unresolved along-look slopes
        :param unresolved_velocity: Include unresolved slope-weighted Bragg range rate
        :param surface_cutoff_wl: Optional wavelength cutoff of the resolved surface

    """

    def __init__(self, k0, inc_angle, pol, dx, dy,
                 wind_U, wind_dir, wind_fetch,
                 sw_spec_func, sw_spread_func, d, numba=True,
                 rmss_x=0.1, rmss_y=0.1, az_span=np.radians(1), use_lut=True, *,
                 unresolved_tilt=False, surface_cutoff_wl=None, unresolved_velocity=True):

        # Save parameters
        self.wind_U = wind_U
        self.wind_dir = wind_dir
        self.wind_fetch = wind_fetch
        self.dx = dx
        self.dy = dy
        self.pol = pol
        self.k0 = k0
        self.inc_angle = inc_angle
        self.d = d
        self.sw_spec_func = sw_spec_func
        self.sw_dir_func = 'native' if sw_spec_func == KUDRY_STEREOID else sw_spread_func

        self._kudry = (kudry_bragg_spectrum(float(wind_U), float(wind_fetch))
                       if sw_spec_func == KUDRY_STEREOID else None)
        if self._kudry is None:
            k = np.arange(1, 2*k0, 0.1)
            spectrum = self.interpolator = spec.models[sw_spec_func](k, wind_U, wind_fetch)
            self.spec_interpolator = interpolate.interp1d(k, spectrum, bounds_error=False, fill_value=1)
        self.numba = numba

        if (self.sw_dir_func == 'none') and (self.sw_spec_func == 'elfouhaily'):
            raise Exception('Elfouhaily spectrum requires a direction function')
        self.unresolved_tilt = bool(unresolved_tilt)
        self.tilt_cutoff_wavenumber = RIM_TILT_CUTOFF_RATIO*k0
        self._tilt_covariance = None
        self._slope_velocity = None
        if self.unresolved_tilt:
            moments = unresolved_slope_covariance(
                self._tilt_spectrum, dx, dy, self.tilt_cutoff_wavenumber, surface_cutoff_wl,
                with_velocity=unresolved_velocity)
            covariance, slope_velocity = moments if unresolved_velocity else (moments, None)
            if np.any(covariance):
                self._tilt_covariance = covariance
                self._slope_velocity = slope_velocity
        self.has_unresolved_velocity = self._slope_velocity is not None
        self.use_lut = bool(use_lut)
        self._power_fields = 4 if self.pol == 'DP' else 2
        if self.use_lut:
            half_span = az_span/2
            az_step, parallel_step, transverse_step = self._lut_steps(0., half_span)
            bounds = np.array([rmss_x, rmss_y])
            if self._tilt_covariance is not None:
                bounds += min(1., half_span + az_step)*bounds[::-1]
            parallel, transverse = [
                np.linspace(-limit, limit, int(np.ceil(2*limit/step))+1)
                for limit, step in zip(5*np.maximum(bounds, .01), (parallel_step, transverse_step))]
            az_limit = half_span + az_step
            azimuths = np.linspace(-az_limit, az_limit, int(np.ceil(2*az_limit/az_step))+1)
            inc_min, inc_max = float(np.min(inc_angle)), float(np.max(inc_angle))
            # Include a midpoint even for narrow swaths and keep wider ones sampled.
            n_inc = max(3, int(np.ceil((inc_max-inc_min)/np.deg2rad(.5)))+1) if inc_max > inc_min else 1
            incidences = np.linspace(inc_min, inc_max, n_inc)
            self._lut_axes = incidences, azimuths, transverse, parallel
            n_fields = self._power_fields*(1 + self.has_unresolved_velocity)
            self._lut = np.empty((n_inc, azimuths.size, transverse.size, parallel.size, n_fields))
            print(f'Bragg LUT grid: {self._lut.shape[:-1]}')
            try:
                for i, incidence in enumerate(incidences):
                    self.inc_angle = incidence
                    for j, azimuth in enumerate(azimuths):
                        self._lut[i, j] = self._lut_plane(
                            azimuth, parallel, transverse, self.has_unresolved_velocity)
            finally:
                self.inc_angle = inc_angle

    def _lut_steps(self, azimuth, half_span=0.):
        if self._tilt_covariance is None:
            # Keep fine sampling where the unsmoothed Bragg cutoff is sharp.
            return np.deg2rad(.05), .0025, .0025
        from_wind_axis = abs((azimuth-self.wind_dir+np.pi/2) % np.pi-np.pi/2)
        if from_wind_axis+half_span > np.deg2rad(30.):
            # Near crosswind the one-sided spectrum can transfer power sharply
            # between the branches, even if their sum is smooth.
            return np.deg2rad(.25), .01, .0025
        return np.deg2rad(1.), .01, .02

    def _tilt_spectrum(self, wavenumber, azimuth):
        relative_azimuth = (azimuth - self.wind_dir + np.pi) % (2*np.pi) - np.pi
        if self._kudry is not None:
            return self._kudry.directional(wavenumber, relative_azimuth)
        radial = spec.models[self.sw_spec_func](wavenumber, self.wind_U, self.wind_fetch)
        angular = spread.models[self.sw_dir_func](
            wavenumber, relative_azimuth, self.wind_U, self.wind_fetch)
        return radial*angular/wavenumber

    def tilt_metadata(self):
        """Store the configured tilt model and its scene-coordinate covariance."""
        metadata = {'bragg_unresolved_tilt': int(self.unresolved_tilt),
                    'bragg_unresolved_velocity': int(self.has_unresolved_velocity)}
        if self.unresolved_tilt:
            covariance = np.zeros((2, 2)) if self._tilt_covariance is None else self._tilt_covariance
            metadata.update(bragg_tilt_cutoff_rad_m=float(self.tilt_cutoff_wavenumber),
                            bragg_unresolved_mss_x=float(covariance[0, 0]),
                            bragg_unresolved_mss_y=float(covariance[1, 1]),
                            bragg_unresolved_slope_cov_xy=float(covariance[0, 1]))
        return metadata

    def _range_rate_covariance(self, azimuth):
        x, y = self._slope_velocity
        return np.cos(self.inc_angle)*(x*np.cos(azimuth)+y*np.sin(azimuth))

    def _lut_plane(self, azimuth, parallel, transverse, with_velocity):
        step = parallel[1]-parallel[0]
        p, t = parallel[None, :], transverse[:, None]
        cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
        if self._tilt_covariance is None:
            # Without slope averaging, the table is in scene slope coordinates.
            x, y = np.broadcast_arrays(p, t)
            power = self.rcs_numba(azimuth, x, y)
            if self.pol == 'DP':
                power = np.concatenate(power, axis=0)
            return power.transpose(1, 2, 0)

        sigma_cells = projected_slope_rms(self._tilt_covariance, azimuth)/step
        if sigma_cells < 1.:
            return self._direct_fields(azimuth, cos_az*p-sin_az*t, sin_az*p+cos_az*t,
                                       with_velocity).transpose(1, 2, 0)
        pad = int(np.ceil(5*sigma_cells))
        p = parallel[0]+np.arange(-pad, parallel.size+pad)[None, :]*step
        power = self.rcs_numba(azimuth, cos_az*p-sin_az*t, sin_az*p+cos_az*t)
        if self.pol == 'DP':
            power = np.concatenate(power, axis=0)
        interior = slice(pad, pad+parallel.size)
        average = gaussian_filter1d(power, sigma_cells, axis=-1, truncate=5.)[..., interior]
        if with_velocity:
            # Gaussian integration by parts gives E[power * range_rate].
            derivative = gaussian_filter1d(power, sigma_cells, axis=-1, truncate=5., order=1)
            moment = derivative[..., interior]*(self._range_rate_covariance(azimuth)/step)
            average = np.concatenate((average, moment), axis=0)
        return average.transpose(1, 2, 0)

    def rcs_fixed_look(self, azimuth, diffx, diffy, rmss_x, rmss_y, *, return_velocity=False):
        """Use a single LUT plane for a constant incidence and azimuth."""
        if self._tilt_covariance is None:
            return self.rcs(azimuth, diffx, diffy, return_velocity=return_velocity)
        cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
        p = cos_az*diffx + sin_az*diffy
        t = -sin_az*diffx + cos_az*diffy
        _, p_step, t_step = self._lut_steps(azimuth)
        p_limit = 5*max(.01, abs(cos_az)*rmss_x + abs(sin_az)*rmss_y)
        t_limit = 5*max(.01, abs(sin_az)*rmss_x + abs(cos_az)*rmss_y)
        parallel = np.linspace(-p_limit, p_limit, int(np.ceil(2*p_limit/p_step))+1)
        transverse = np.linspace(-t_limit, t_limit, int(np.ceil(2*t_limit/t_step))+1)
        with_velocity = return_velocity and self.has_unresolved_velocity
        plane = self._lut_plane(azimuth, parallel, transverse, with_velocity)
        axes = np.ravel(self.inc_angle), np.array([azimuth]), transverse, parallel
        fields = self._sample_lut(plane[None, None], axes, azimuth, p, t, plane.shape[-1])
        outside = (abs(p) > p_limit) | (abs(t) > t_limit)
        if np.any(outside):
            fields[:, outside] = self._direct_fields(azimuth, diffx[outside][None, :],
                                                     diffy[outside][None, :], with_velocity)[:, 0]
        return self._format_fields(fields, return_velocity)

    def _bragg_spectrum(self, wavenumber, direction):
        if self._kudry is not None:
            return self._kudry.directional(wavenumber, direction)
        k = np.array([wavenumber, wavenumber])
        spectrum = self.spec_interpolator(wavenumber)
        return (spectrum / k *
                spread.models[self.sw_dir_func](k, direction, self.wind_U, self.wind_fetch))

    def rcs(self, az_angle, diffx, diffy, *, return_velocity=False):
        """Return Bragg power and optionally its signed unresolved range rate.

        Power and velocity have the same branch and polarization layout. A
        disabled or empty unresolved band returns None for the velocity.
        """
        if self.use_lut:
            return self.rcs_lut(az_angle, diffx, diffy, return_velocity=return_velocity)
        with_velocity = return_velocity and self.has_unresolved_velocity
        return self._format_fields(self._direct_fields(az_angle, diffx, diffy, with_velocity),
                                   return_velocity)

    def _direct_fields(self, az_angle, diffx, diffy, with_velocity):
        evaluate = self.rcs_numba if self.numba else self.rcs_classic
        if self._tilt_covariance is None:
            powers = evaluate(az_angle, diffx, diffy)
            return np.concatenate(powers, axis=0) if self.pol == 'DP' else powers

        sigma = projected_slope_rms(self._tilt_covariance, az_angle)
        delta_x, delta_y = sigma*np.cos(az_angle), sigma*np.sin(az_angle)
        if with_velocity:
            covariance = self._range_rate_covariance(az_angle)
            velocity_scale = np.divide(covariance, sigma, out=np.zeros_like(covariance), where=sigma > 0)
        average = moment = None
        for offset, weight in zip(_TILT_NODES, _TILT_WEIGHTS):
            power = evaluate(az_angle, diffx+offset*delta_x, diffy+offset*delta_y)
            if self.pol == 'DP':
                power = np.concatenate(power, axis=0)
            if average is None:
                average = weight*power
                if with_velocity:
                    moment = (weight*offset*velocity_scale)*power
            else:
                average += weight*power
                if with_velocity:
                    moment += (weight*offset*velocity_scale)*power
        return np.concatenate((average, moment), axis=0) if with_velocity else average

    def _format_fields(self, fields, return_velocity):
        power = fields[:self._power_fields]
        powers = (power[:2], power[2:]) if self.pol == 'DP' else power
        if not return_velocity:
            return powers
        velocity = None
        if self.has_unresolved_velocity:
            rate = np.divide(fields[self._power_fields:], power, out=np.zeros_like(power), where=power > 0)
            velocity = (rate[:2], rate[2:]) if self.pol == 'DP' else rate
        return powers, velocity

    def rcs_lut(self, az_angle, diffx, diffy, *, return_velocity=False):
        if self._tilt_covariance is not None:
            cos_az, sin_az = np.cos(az_angle), np.sin(az_angle)
            diffx, diffy = cos_az*diffx + sin_az*diffy, -sin_az*diffx + cos_az*diffy
        n_fields = self._lut.shape[-1] if return_velocity else self._power_fields
        fields = self._sample_lut(self._lut, self._lut_axes, az_angle, diffx, diffy, n_fields)
        return self._format_fields(fields, return_velocity)

    def _sample_lut(self, table, axes, azimuth, parallel, transverse, n_fields):
        coordinates = (self.inc_angle, azimuth, transverse, parallel)
        shape = np.broadcast_shapes(*(np.shape(axis) for axis in coordinates))
        rows = shape[0] if len(shape) > 1 else 1
        incidence, azimuth, transverse, parallel = [
            np.broadcast_to(axis, shape).reshape(rows, -1) for axis in coordinates]
        origin = np.array([axis[0] for axis in axes])
        inverse_steps = np.array([1/(axis[1]-axis[0]) if axis.size > 1 else 0. for axis in axes])
        return _linear_lut(table, incidence, azimuth, transverse, parallel,
                           origin, inverse_steps, n_fields).reshape((n_fields, *shape))

    def rcs_classic(self, az_angle, diffx, diffy):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """

        # Parallel (s_p) and orthogonal (s_t) slopes
        cos_az = np.cos(az_angle)
        sin_az = np.sin(az_angle)
        # s_p = np.arctan(cos_az * diffx + sin_az * diffy)
        # s_t = np.arctan(-sin_az * diffx + cos_az * diffy)
        s_p = ne.evaluate("arctan(cos_az * diffx + sin_az * diffy)")
        s_t = ne.evaluate("arctan(-sin_az * diffx + cos_az * diffy)")

        # Effective local incidence angle (6)
        cos_s_t = np.cos(s_t)
        cos_s_t_2 = cos_s_t**2
        sin_s_t_2 = 1 - cos_s_t_2
        sin_inc_anglep = np.sin(self.inc_angle - s_p)
        cos_inc_anglep = np.cos(self.inc_angle - s_p)
        cos_inc_anglep_2 = cos_inc_anglep**2
        sin_inc_anglep_2 = sin_inc_anglep**2
        cos_theta_i = cos_inc_anglep * cos_s_t
        sin_theta_i_2 = 1 - cos_theta_i**2
        #theta_i = np.arccos(np.cos(self.inc_angle - s_p) * np.cos(s_t))

        # Complex scattering coefficient (3a, 3b)
        b_hh = const.epsilon_sw / (cos_theta_i + np.sqrt(const.epsilon_sw))**2.
        b_vv = (((const.epsilon_sw**2.) * (1. + sin_theta_i_2)) /
                ((const.epsilon_sw * cos_theta_i + np.sqrt(const.epsilon_sw))**2.))

        # Weighting function (10) & Dimensions to mace RCS (not NRCS)
        w = cos_inc_anglep/(np.cos(self.inc_angle) * np.cos(s_p))
        # T(s_p, s_n) (5)
        sin_s_t_2_over_sin_theta_i_2 = sin_s_t_2 / sin_theta_i_2
        sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 = sin_inc_anglep_2 * cos_s_t_2 / sin_theta_i_2
        F0 = 8 * np.pi * (self.k0 * cos_theta_i)**4
        if self.pol == 'vv' or self.pol == 'DP':
            T_vv = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_vv) + (sin_s_t_2_over_sin_theta_i_2 * b_hh))**2.)
            T_vv = w * T_vv
        else:
            T_vv = 0
        if self.pol == 'hh' or self.pol == 'DP':
            T_hh = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_hh) + (sin_s_t_2_over_sin_theta_i_2 * b_vv))**2.)
            T_hh = w * T_hh
        else:
            T_hh = 0

        # T = T*w

        # Bragg wave number magnitude and direction (7) (8)
        k_b = 2.*self.k0*np.sqrt(sin_inc_anglep_2 + (cos_inc_anglep_2*sin_s_t_2))
        k_b = np.where(k_b > (2 * self.k0), 0, k_b)
        phi_b = az_angle + np.arctan((cos_inc_anglep * np.sin(-s_t)) / np.sin(self.inc_angle - s_p))

        # Retain the two progressive Bragg directions for Doppler.
        theta_inp = np.angle(np.exp(1j * (np.array([phi_b, phi_b + np.pi]) - self.wind_dir)))
        spectrum = self._bragg_spectrum(k_b, theta_inp)

        # Calculate RCS & Filter result
        # tan_inc_angle_md = np.tan(self.inc_angle - self.d/2.)
        # tan_inc_angle_pd = np.tan(self.inc_angle + self.d/2.)
        # bad_ones = np.where(np.logical_or(s_p < tan_inc_angle_md, s_p > tan_inc_angle_pd))
        bad_ones = np.where(4 * sin_inc_anglep_2 < (self.d**2))
        if self.pol == 'vv':
            rcs = T_vv * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        elif self.pol == 'hh':
            rcs = T_hh * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        else:
            rcs_vv = T_vv * spectrum * self.dx * self.dy
            # rcs_vv[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[0])
            # rcs_vv[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[1])
            rcs_vv[0][bad_ones] = 0
            rcs_vv[1][bad_ones] = 0
            rcs_hh = T_hh * spectrum * self.dx * self.dy
            # rcs_hh[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[0])
            # rcs_hh[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[1])
            # rcs_hh[0][bad_ones] = 0
            rcs_hh[1][bad_ones] = 0
            return (rcs_hh, rcs_vv)

    @staticmethod
    @njit(parallel=True)
    def _rcs_numba(inc_angle, az_angle, diffx, diffy, k0, pol, wind_dir, d):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """

        # Parallel (s_p) and orthogonal (s_t) slopes
        cos_az = np.cos(az_angle)
        sin_az = np.sin(az_angle)
        s_p = np.arctan(cos_az * diffx + sin_az * diffy)
        s_t = np.arctan(-sin_az * diffx + cos_az * diffy)
        # s_p = ne.evaluate("arctan(cos_az * diffx + sin_az * diffy)")
        # s_t = ne.evaluate("arctan(-sin_az * diffx + cos_az * diffy)")

        # Effective local incidence angle (6)
        cos_s_t = np.cos(s_t)
        cos_s_t_2 = cos_s_t**2
        sin_s_t_2 = 1 - cos_s_t_2
        sin_inc_anglep = np.sin(inc_angle - s_p)
        cos_inc_anglep = np.cos(inc_angle - s_p)
        cos_inc_anglep_2 = cos_inc_anglep**2
        sin_inc_anglep_2 = sin_inc_anglep**2
        cos_theta_i = cos_inc_anglep * cos_s_t
        sin_theta_i_2 = 1 - cos_theta_i**2
        #theta_i = np.arccos(np.cos(self.inc_angle - s_p) * np.cos(s_t))

        # Complex scattering coefficient (3a, 3b)
        b_hh = const.epsilon_sw / (cos_theta_i + np.sqrt(const.epsilon_sw))**2.
        b_vv = (((const.epsilon_sw**2.) * (1. + sin_theta_i_2)) /
                ((const.epsilon_sw * cos_theta_i + np.sqrt(const.epsilon_sw))**2.))

        # Weighting function (10) & Dimensions to mace RCS (not NRCS)
        w = cos_inc_anglep/(np.cos(inc_angle) * np.cos(s_p))
        # T(s_p, s_n) (5)
        sin_s_t_2_over_sin_theta_i_2 = sin_s_t_2 / sin_theta_i_2
        sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 = sin_inc_anglep_2 * cos_s_t_2 / sin_theta_i_2
        F0 = 8 * np.pi * (k0 * cos_theta_i)**4
        #T_vv = None
        #T_hh = None
        if pol == 'vv' or pol == 'DP':
            T_vv = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_vv) + (sin_s_t_2_over_sin_theta_i_2 * b_hh))**2.)
            T_vv = w * T_vv

        if pol == 'hh' or pol == 'DP':
            T_hh = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_hh) + (sin_s_t_2_over_sin_theta_i_2 * b_vv))**2.)
            T_hh = w * T_hh


        # Bragg wave number magnitude and direction (7) (8)
        k_b = 2 * k0 * np.sqrt(sin_inc_anglep_2 + (cos_inc_anglep_2*sin_s_t_2))
        k_b = np.where(k_b > (2 * k0), 0, k_b)
        phi_b = az_angle + np.arctan((cos_inc_anglep * np.sin(-s_t)) / np.sin(inc_angle - s_p))
        theta_inp = np.empty((2,) + phi_b.shape)
        theta_inp[0] = phi_b - wind_dir
        theta_inp[1] = phi_b + np.pi - wind_dir
        # theta_inp = np.array([phi_b, phi_b + np.pi]) - wind_dir
        theta_inp = np.angle(np.exp(1j * theta_inp))
        bad_ones = np.where(4 * sin_inc_anglep_2 < (d**2))
        # Ugly return, but it is necessary with Numba. Numba does not like to to have a particular
        # variable, e.g. T_hh, have dimensions that depend on an if statement.
        if pol == 'hh':
            return k_b, theta_inp, T_hh, T_hh, bad_ones
        elif pol == 'vv':
            return k_b, theta_inp, T_vv, T_vv, bad_ones
        else:
            return k_b, theta_inp, T_hh, T_vv, bad_ones

    def rcs_numba(self, az_angle, diffx, diffy):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """
        if type(az_angle) is np.ndarray:
            az_angle_ = ne.evaluate("az_angle * ones_like(diffx)")
        else:
            az_angle_ = az_angle
        if type(self.inc_angle) is np.ndarray:
            inc_angle_ = self.inc_angle
            inc_angle_ = ne.evaluate("inc_angle_ * ones_like(diffx)")
        else:
            inc_angle_ = self.inc_angle
        k_b, theta_inp, T_hh, T_vv, bad_ones = self._rcs_numba(inc_angle_, az_angle_, diffx, diffy, self.k0, self.pol, self.wind_dir, self.d)
        spectrum = self._bragg_spectrum(k_b, theta_inp)

        # Calculate RCS & Filter result
        # tan_inc_angle_md = np.tan(self.inc_angle - self.d/2.)
        # tan_inc_angle_pd = np.tan(self.inc_angle + self.d/2.)
        # bad_ones = np.where(np.logical_or(s_p < tan_inc_angle_md, s_p > tan_inc_angle_pd))

        if self.pol == 'vv':
            rcs = T_vv * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        elif self.pol == 'hh':
            rcs = T_hh * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        else:
            rcs_vv = T_vv * spectrum * self.dx * self.dy
            # rcs_vv[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[0])
            # rcs_vv[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[1])
            rcs_vv[0][bad_ones] = 0
            rcs_vv[1][bad_ones] = 0
            rcs_hh = T_hh * spectrum * self.dx * self.dy
            # rcs_hh[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[0])
            # rcs_hh[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[1])
            # rcs_hh[0][bad_ones] = 0
            rcs_hh[1][bad_ones] = 0
            return (rcs_hh, rcs_vv)


if __name__ == '__main__':
    from matplotlib import pyplot as plt
    print("Testing")
    rrcs = RCSRomeiser97(2*np.pi*5.4e9/const.c, np.radians(40), 'DP', 1, 1, 10, 10, 1e5, 'elfouhaily', 'elfouhaily', 0.125)
    kb = (2*np.pi*5.4e9/const.c
          * np.sin(np.linspace(np.radians(30), np.radians(50))))
    plt.figure()
    plt.plot(kb, rrcs.spec_interpolator(kb))
    slopex = 0.05 * np.random.randn(2048,2048)
    slopey = 0.05 * np.random.randn(2048,2048)
    sh, sv = rrcs.rcs(0,slopex, slopey)
    print(sv.mean())
    shn, svn = rrcs.rcs_classic(0,slopex, slopey)
    print(svn.mean())
    # %timeit sh, sv = rrcs.rcs(0,slopex, slopey)
    # %timeit sh, sv = rrcs.rcs_classic(0,slopex, slopey)
    # kk = np.arange(10)
    # type(kk) is np.ndarray
