"""Unchanged DKPN pure signal classes extracted from official MIT core.py.
Pinned commit cbced5a58282ff6ad2703f9c9f41f8728e334bd0; see LICENSE.md.
DKPN/PhaseNet neural model classes and unrelated model imports are omitted.
The original PreProc __call__/work methods remain but D3 calls matrix only.
"""
import copy
import numpy as np
from obspy.core import Trace
from obspy.signal.filter import bandpass
from scipy.signal import lfilter

class PreProc(object):
    def __init__(self, **kwargs):
        self.stream = None  # --> Instantiated everytime in the work() class-method
        self.__dict__.update(kwargs)
        self.eps = 1e-10

    def __call__(self, state_dict):
        """
        Provides an augmentation for seisbench.generate.generator.GenericGenerator.add_augmentations().
        """

        labels, metadata_labels = state_dict["y"]
        waveforms, metadata_waveforms = state_dict["X"]  # metadata is the relevant row-field of CSV
        waveforms = self.__matrix_cfs__(waveforms)

        # ================================  Emulates WINDOW-LEVEL NORM
        # --- Remove FP stabilization
        fstab = int(metadata_waveforms["trace_sampling_rate_hz"]*self.fp_stabilization)
        waveforms = waveforms[:, fstab:(3001+fstab)]
        labels = labels[:, fstab:(3001+fstab)]

        # --- NORMALIZE  FP-CF matrix with the matrix STD
        waveforms[0:3, :] = waveforms[0:3, :] / (
            np.std(waveforms[0:3, :], axis=1, keepdims=True) + 1e-10
            )

        # --- NORMALIZE  MODULUS matrix with the its STD
        waveforms[4, :] = waveforms[4, :] / (
            np.std(waveforms[4, :], axis=-1, keepdims=True) + 1e-10
            )

        state_dict["X"] = (waveforms, metadata_waveforms)  # OVERRIDE MATRIX --> OUTPUT
        state_dict["y"] = (labels, metadata_labels)  # OVERRIDE MATRIX --> OUTPUT

    def __matrix_cfs__(self, MM):
        """ Given a matrix in input, it returns the new CFs only """

        # --- DEMEAN
        MM = MM - np.mean(MM, axis=1, keepdims=True)

        # --- NORMALIZE  input stream matrix (3C) with the matrix standard deviation
        MM = MM / (
            np.std(MM, axis=1, keepdims=True) + self.eps
            )

        # ===========================  GO CALCULATE
        fp_cf_waveforms = []
        fp_band_data = []
        fp_max_arrays_band = []
        fp_max_arrays_val = []

        for _idx, arr in enumerate(MM):

            # ====================
            # 1) Run FBsummary
            summary = FBSummary(arr,
                                sampling_rate=100.0,
                                npts=arr.shape[0],
                                t_long=self.t_long,
                                freqmin=self.freqmin,
                                corner=self.corner,
                                perc_taper=self.perc_taper,
                                mode=self.mode)

            fp_cf_waveforms.append(summary.summary)

            fp_band_data.append(summary.BF)
            fp_max_array_band = np.argmax(summary.FC, axis=0)
            fp_max_arrays_band.append(fp_max_array_band)
            fp_max_array_val = summary.summary
            fp_max_arrays_val.append(fp_max_array_val)

        fp_cf_waveforms = np.asarray(fp_cf_waveforms)

        if self.clip > 0.0:
            fp_cf_waveforms = np.clip(fp_cf_waveforms, a_min=None, a_max=self.clip)
        if self.log:
            fp_cf_waveforms = np.log10(fp_cf_waveforms + 1.0)
        if self.normalize:
            fp_cf_waveforms = fp_cf_waveforms / (
                np.amax(np.abs(fp_cf_waveforms), axis=(0,1), keepdims=True) + self.eps)

        # fp_cf_waveforms contains the array of CF
        # ====================
        # 2) Run polarization
        fp_band_data = np.asarray(fp_band_data)
        fp_max_arrays_band = np.asarray(fp_max_arrays_band)     # [nchan, npts]
        fp_max_arrays_band_amax = np.amax(fp_max_arrays_band, axis=0)       # [npts]
        band_amax = -1
        if self.use_amax_only:
            fp_max_arrays_val = np.asarray(fp_max_arrays_val)       # [nchan, npts]
            fp_max_arrays_val_argmax_ndx = np.argmax(fp_max_arrays_val)
            index_amax = np.unravel_index(fp_max_arrays_val_argmax_ndx, fp_max_arrays_val.shape)
            band_amax = fp_max_arrays_band[index_amax]

        result_dict = self.PolarizationFP(fp_band_data, fp_max_arrays_band_amax, band_amax)

        # --- Add Incidence
        fp_cf_waveforms = np.append(fp_cf_waveforms,
                                    [result_dict["incidence"]],
                                    axis=0)

        # --- Add Modulus
        fp_cf_waveforms = np.append(fp_cf_waveforms,
                                    [result_dict["modulus"]],
                                    axis=0)

        # --- Bring everything to float32
        fp_cf_waveforms = fp_cf_waveforms.astype("float32")

        return fp_cf_waveforms

    def get_stream(self):
        return self.stream

    def work(self, stream):
        """
        Main Order of pre-processing extrapolated from Anthony's notebooks
            # Preproc
            - Obspy simply remove mean (trace-by-trace)
            - Obspy detrend linear
            # Create CF
            - CF
            - Polarization
            - Normalize final transformations
            # Normalizing
            - normalize the CF-FP data with the "peak" method
            - normalize the CF-Modulus with its peak.
            # Final
            - cut the fp_stabilization from the start-trace
        """

        # ==============================================
        # 0) To avoid and fill the possible trace gaps,
        #    I will use the merge method with 0-padding
        #
        #    This will help with the extraction of
        #    correct stats metadata.
        # ==============================================

        self.stream = stream

        self.stream.merge(method=0,
                          fill_value="interpolate",
                          interpolation_samples=0)
        self.stream.sort(keys=["channel"], reverse=True)   # bring back EVERYTIME chanorder ZNE
        self.stream.detrend('linear')                      # Perform a linear detrend on the data  (in original PhasePapy)

        # --- Create a matrix to easen the operation
        MM = np.zeros([3, len(self.stream[0].data)])
        for idx in range(3):
            MM[idx, :] = self.stream[idx].data

        fp_cf_waveforms = self.__matrix_cfs__(MM)

        # Post CF calculations done at a window level.
        # ====================  Populate the out-stream
        # channel_order.append(copy.deepcopy(trace.stats))
        for _idx, _cfdata in enumerate(fp_cf_waveforms):
            if _idx < 3:
                # Overriding the data of the 3 component
                self.stream[_idx].data = _cfdata

                # v0.2
                self.stream[_idx].stats.channel = (
                    "CF"+self.stream[_idx].stats.channel[-1]
                    )

                # # v0.3
                # self.stream[_idx].stats.channel = (
                #     self.stream[_idx].stats.channel[-1]*3
                #     )

            elif _idx == 3:
                # Take the metadata from the first trace
                # they should be equal with the other
                # (i.e. staname, sampling rate ...)
                _cfstats = copy.deepcopy(self.stream[0].stats)

                # _cfstats.channel = "III"  # just modify the NAME --> incidence
                _cfstats.channel = "CFI"  # just modify the NAME --> incidence

                self.stream += Trace(data=_cfdata,
                                     header=_cfstats)
            elif _idx == 4:
                # Take the metadata from the first trace
                # they should be equal with the other
                # (i.e. staname, sampling rate ...)
                _cfstats = copy.deepcopy(self.stream[0].stats)

                # _cfstats.channel = "MMM"  # just modify the NAME --> incidence
                _cfstats.channel = "CFM"  # just modify the NAME --> incidence

                self.stream += Trace(data=_cfdata,
                                     header=_cfstats)

        # # ==================== FP_ STABILIZATION
        # print("DEBUG: removing the first %.2f seconds of trace" % self.fp_stabilization)
        # for _tr in self.stream:
        #     _tr.trim(_tr.stats.starttime + self.fp_stabilization,
        #              _tr.stats.endtime)
        # # ----------------------------------------------------------   END WORK

    def PolarizationFP(self, fp_band_data, fp_max_arrays_band_amax,
                       band_amax=-1):

        nband = band_amax
        res = []

        if self.use_amax_only:
            res = self.incidence_modulus(fp_band_data[0][nband], fp_band_data[1][nband], fp_band_data[2][nband])
        else:
            trace_len = len(fp_band_data[0][0])
            data = fp_band_data[:, fp_max_arrays_band_amax, np.arange(trace_len, dtype=int)]
            res = self.incidence_modulus(data[0], data[1], data[2])
        #
        result_dict = {
                    "incidence": res[0],
                    "modulus": res[1],
                    }
        return result_dict

    def incidence_modulus(self, vertical, north, east):
        """
        Computes the single point, instantaneous particle-motion azimuth, incidence and magnitude of a 3-comp time-series

        :param vertical: ZNE trace data
        :type float
        :returns:  incidence (-1.0 (down) -> 0 (horiz) -> 1.0 (up)) and modulus
        """

        hxy = np.hypot(north, east)
        modulus = np.hypot(hxy, vertical)
        # if no horizontal signal, set incidence to 0
        if np.max(hxy) > np.max(vertical) / 1000.0:
            incidence = np.arctan2(vertical, hxy)   # -pi (down) -> 0 (horiz) -> pi (up)
            incidence = incidence / (np.pi / 2.0)   # -1.0 (down) -> 0 (horiz) -> 1.0 (up)  # BUGFIX
        else:
            incidence = np.zeros_like(vertical)
        if self.log:
            modulus = np.log10(modulus + 1.0)
        if self.normalize:
            modulus = modulus / (np.max(modulus + 1e-6))    # normalized

        return [incidence, modulus]

class FBSummary():
    """
    The class summarizes all bands CFn, threshold level, cleans the false picks,
    determines uncertainty, polarity and plots band filtered data, statistics
    for each band, and CF.
    """

    def __init__(self,
                 data,
                 npts=3001,
                 sampling_rate=100.0,
                 t_long=5,
                 freqmin=1,
                 corner=1,
                 perc_taper=0.1,
                 mode='rms',
                 t_ma=20,
                 nsigma=6,
                 t_up=0.78,
                 nr_len=2,
                 nr_coeff=2,
                 pol_len=10,
                 pol_coeff=10,
                 uncert_coeff=3):

        # #====OLD
        # self.tr = tr
        # self.stats = self.tr.stats
        self.data = data
        self.npts = npts
        self.sampling_rate = sampling_rate
        self.delta = 1/self.sampling_rate
        self.summary = None  # to make sure we reset everytime the array MB

        # --------------------------------
        self.t_long = t_long
        self.freqmin = freqmin
        self.cnr = corner
        self.perc_taper = perc_taper
        self.statistics_mode = mode
        self.t_ma = t_ma
        self.nsigma = nsigma
        self.t_up = t_up
        self.nr_len = nr_len
        self.nr_coeff = nr_coeff
        self.pol_len = pol_len
        self.pol_coeff = pol_coeff
        self.uncert_len = self.t_ma
        self.uncert_coeff = uncert_coeff
        # --------------------------------

        self.FC, self.BF = self._statistics_decay()
        self.summary = np.amax(self.FC, axis=0)

    def _rms(self, x, axis=None):
        """ Function to calculate the root mean square value of an array.
        """
        return np.sqrt(np.mean(x**2, axis=axis))

    def _N_bands(self):
        """ Determine number of band n_bands in term of sampling rate.
        """
        Nyquist = self.sampling_rate / 2.0
        n_bands = int(np.log2(Nyquist / 1.5 / self.freqmin)) + 1
        return n_bands

    def filter(self):
        """ Filter data for each band.
        """
        n_bands = self._N_bands()
        # create zeros 2D array for BF
        BF = np.zeros(shape=(n_bands, self.npts))

        for j in range(n_bands):
            octave_high = (self.freqmin + self.freqmin * 2.0) / 2.0 * (2**j)
            octave_low = octave_high / 2.0
            BF[j] = bandpass(self.data, octave_low, octave_high,
                             self.sampling_rate,
                             corners=self.cnr,
                             zerophase=False)
            # BF[j] = cosine_taper(self.npts, self.perc_taper) * BF[j]

        return BF

    def get_summary(self):
        return self.summary

    def _statistics_decay(self):
        """ Calculate statistics for each band.
        """
        n_bands = self._N_bands()

        npts_t_long = int(self.t_long / self.delta)
        decay_const = 1.0 - (1.0 / npts_t_long)
        # one_minus_decay_const = 1.0 - decay_const
        decay_factor = self.delta / self.t_long
        decay_const = 1.0 - decay_factor

        # BF: band filtered data
        BF = self.filter()

        # E: the instantaneous energy
        E = np.power(BF, 2)

        # create zeros 2D array for rmsE, aveE and sigmaE
        aveE = np.zeros(shape=(n_bands, self.npts))
        if self.statistics_mode == 'rms':  # ALomax #
            rmsE = np.zeros(shape=(n_bands, self.npts))
        elif self.statistics_mode == 'std':  # ALomax #
            sigmaE = np.zeros(shape=(n_bands, self.npts))

        # range starts from 1, not 0, because recursive-decay algorithm requires previous value
        if self.statistics_mode == 'rms':  # ALomax #
            E_2 = np.power(E, 2)
            # lfilter(b, a, x, axis=- 1, zi=None)
            # a[0]*y[n] = b[0]*x[n] + b[1]*x[n-1]
            aveE = lfilter([decay_factor], [1.0, -decay_const], E_2, axis=1)
            sqrt_aveE = np.sqrt(aveE)
            rmsE = lfilter([decay_factor], [1.0, -decay_const], sqrt_aveE, axis=1)
        elif self.statistics_mode == 'std':  # ALomax #
            raise NotImplementedError(
                self.__class__.__name__ + "._statistics_decay(statistics_mode=='std')")

        # calculate statistics
        if self.statistics_mode == 'rms':
            FC = np.abs(E)/(rmsE + 1.0e-6)
        elif self.statistics_mode == 'std':
            FC = np.abs(E-aveE)/(sigmaE)

        # reassign FC values for the very beginning couple samples to avoid
        # unreasonable large FC from poor sigmaE
        S = self.t_long
        L = int(round(S/self.delta,0))
        for k in range(L):
            FC[:, k] = 0

        # ALomax#return FC
        return FC, BF

# Same two official post-crop std expressions, caller supplies local support.
def training_std_without_crop(features):
    waveforms = np.array(features, copy=True)
    waveforms[0:3, :] = waveforms[0:3, :] / (np.std(waveforms[0:3, :], axis=1, keepdims=True) + 1e-10)
    waveforms[4, :] = waveforms[4, :] / (np.std(waveforms[4, :], axis=-1, keepdims=True) + 1e-10)
    return waveforms
