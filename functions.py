import os
from itertools import combinations

import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as sc
from scipy.constants import c
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

import astropy.units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

import covseisnet as csn
from obspy import Stream, Trace, UTCDateTime
from obspy.clients.fdsn import Client

from pycbc.detector import Detector
from pycbc.types import TimeSeries
from pycbc.waveform import get_td_waveform

try:
    from gwpy.timeseries import TimeSeries as gwpyTimeSeries
except ImportError:
    !pip install -q "gwpy==3.0.13"
    from gwpy.timeseries import TimeSeries as gwpyTimeSeries

from gwpy.signal import filter_design

import ipywidgets as widgets
import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import display
from ipywidgets import interact

%matplotlib widget
mpl.rcParams["axes.formatter.use_mathtext"] = False
mpl.rcParams["axes.unicode_minus"] = False


#Coordinates of the three detectors (lat,lon) in degrees

h1 = EarthLocation(lat=46.45528*u.deg, lon=-119.40778*u.deg)
l1 = EarthLocation(lat=30.56306*u.deg, lon=-90.77444*u.deg)
v1 = EarthLocation(lat=43.6313*u.deg, lon=10.5045*u.deg)

#Coordinates of the detectors in cartesian frame and direction of their arms
DETECTORS = { 'H1': { 'pos': get_xyz(h1), 
                     'u_arm': np.array([-0.2238, 0.7999, 0.5569]),
                     'v_arm': np.array([-0.9140, 0.0261, -0.4049]), },
             'L1': {  'pos': get_xyz(l1),
                    'u_arm': np.array([-0.0112, -0.8653, 0.5011]), 
                    'v_arm': np.array([-0.9387, 0.2312, -0.3705]), }, 
             'V1': {  'pos': get_xyz(v1),
                    'u_arm': np.array([-0.7005, 0.2085, 0.6826]), 
                    'v_arm': np.array([-0.0538, -0.9616, 0.2692]), }, }

def get_xyz(location):
    '''
    Extract the geocentric Cartesian coordinates of a detector location.
    '''
    xyz = location.to_geocentric()
    return np.array([coord.to_value(u.m) for coord in xyz])

def planck_taper(t,t1,t2):
    '''
    Generate a Planck-taper window to smoothly reduce signal amplitudes.

    The window is zero before t1, smoothly increases between t1 and t2,
    and reaches one after t2. It is used to avoid sharp signal edges.
    '''
    
    window = np.ones_like(t,dtype=float)
    mask_zero = t<=t1
    mask_trans=(t>t1)&(t<t2)

    window[mask_zero]=0

    t_tr=t[mask_trans]
    dt = t2-t1

    z=(dt/(t_tr-t1))+(dt/(t_tr-t2))
    window[mask_trans]=1/(np.exp(z)+1)

    return window

def generate_polarizations(tf, f0,f1,inclination):
    '''
    Generate synthetic gravitational-wave plus and cross polarizations.
    The signal is modelled as a chirp with an increasing frequency,
    a time-dependent amplitude and an inclination-dependent polarization
    amplitude. A sampling frequency of 4096 Hz is used.
    '''

    fs = 4096
    eps=0.001
    k=200

    t = np.arange(0,tf,1/fs)

    #post-Newtonian inspiral growth
    montee = (tf-t+eps)**(-0.25)

    #smoothing windows
    t2_taper = 2/f0
    
    taper_debut = planck_taper(t,t1=0,t2=t2_taper)
    taper_fin = 1/(1+np.exp(k*(t-(tf-0.015))))
    
    #amplitude envelope
    amplitude = montee*taper_debut*taper_fin
    amplitude = amplitude/np.max(amplitude)
    amplitude *=10**(-20)

    #hyperbolic frequency sweep
    phase_plus = sc.chirp(t,f0,tf,f1, 'hyperbolic',phi=0)
    phase_cross = sc.chirp(t,f0,tf,f1, 'hyperbolic',phi=-90)

    #polarizations
    factor_plus = 0.5*(1+np.cos(inclination)**2)
    factor_cross = np.cos(inclination)

    h_plus=amplitude*factor_plus*phase_plus
    h_cross=amplitude*factor_cross*phase_cross

    return t, h_plus,h_cross

def get_antenna_pattern(det_name, alpha, delta,psi, date):
    ''' 
    Compute the antenna response factors of a gravitational-wave detector.
    The response depends on the detector orientation, the source sky
    position, the polarization angle and the observation date.
    The Earth's rotation is taken into account through the sidereal time.
    '''
    #conversions of the angles in radians
    alpha = np.radians(alpha)
    delta = np.radians(delta)
    psi = np.radians(psi)
    
    t = Time(date)
    GMST = t.sidereal_time('mean','greenwich')
    theta_G = GMST.to_value(u.rad)

    det = DETECTORS[det_name]
    r_det = det['pos']
    u_arm = det['u_arm']/np.linalg.norm(det['u_arm'])
    v_arm=det['v_arm']/np.linalg.norm(det['v_arm'])

    phi=alpha-theta_G

    #Orthonormal basis vectors
    theta_hat = np.array([np.sin(delta)*np.cos(phi), np.sin(delta)*np.sin(phi), -np.cos(delta)])
    phi_hat = np.array([-np.sin(phi), np.cos(phi), 0.0])

    #wave polarization basis
    p = theta_hat*np.cos(psi) + phi_hat*np.sin(psi) 
    q = -theta_hat*np.sin(psi) + phi_hat*np.cos(psi) 

    #detector response tensor
    D = 0.5*(np.outer(u_arm, u_arm) - np.outer(v_arm, v_arm))

    #polarization tensors
    e_plus = np.outer(p, p) - np.outer(q, q) 
    e_cross = np.outer(p, q) + np.outer(q, p) 

    #antenna pattern functions
    F_plus = np.sum(D* e_plus) 
    F_cross = np.sum(D* e_cross)
    
    return F_plus, F_cross

def projection(det_name, t, h_plus,h_cross,alpha,delta,psi,date):
    '''
    Project the gravitational-wave polarizations onto a detector.
    Combines the plus and cross polarizations using the antenna response
    factors of the selected detector to obtain the measured strain.
    '''
    #antenna pattern functions
    F_p,F_c = get_antenna_pattern(det_name,alpha,delta,psi,date)
    #measured strain = linear combination
    h_det = F_p*h_plus+F_c*h_cross
    return h_det

def get_travel_time(detecteur_1,detecteur_2, alpha, delta, date):
    '''
    Calculate the gravitational-wave arrival-time difference between
    two detectors.
    The time delay is determined by the projection of the baseline
    separating the detectors onto the source direction.
    '''
    
    alpha = np.radians(alpha)
    delta = np.radians(delta)
    t = Time(date)
    GMST = t.sidereal_time('mean','greenwich')
    theta_G = GMST.to_value(u.rad)

    det1 = DETECTORS[detecteur_1]
    det2 = DETECTORS[detecteur_2]

    #baseline vector linking the detectors
    b = det2['pos']-det1['pos']

    #vector pointing toward the gravitational wave source in the sky
    s_x = np.cos(delta)*np.cos(alpha-theta_G)
    s_y = np.cos(delta)*np.sin(alpha-theta_G)
    s_z = np.sin(delta)
    
    s_terre = np.array([s_x,s_y,s_z])

    #time delay
    delta_t = (-1/c)*np.dot(b,s_terre)
    
    return delta_t

def add_background(strain, size, t0, fs=4096):
    '''
    Embed a gravitational-wave signal in a zero-filled time series.
    The signal is placed at the specified time offset within a longer
    time series, allowing signals from different detectors to be aligned
    and compared on a common time axis.
    '''
    
    y = np.zeros(size*fs)
    start=t0*fs
    y[int(start):int(start+len(strain))] = strain

    time = np.arange(0,size,1/fs)

    return time, y
def colored_noise(data):
    '''
    Generate a colored-noise realization from an input time series.
    The Fourier amplitudes are preserved while their phases are randomized,
    producing a noise signal with a similar spectral amplitude distribution.
    '''
    
    n_samples = len(data)

    #fourier transform of the noise
    spec_noise = np.fft.rfft(data.value)

    #randomisation of the phase
    phase_random = np.random.normal(0,2*np.pi,len(spec_noise))

    #first and Nyquist frequency set to 0
    phase_random[0] = 0.0
    if n_samples % 2 == 0:
        phase_random[-1] = 0.0

    #multiplication of the spectrum with the random phase
    colored_fft = spec_noise*np.exp(1j*phase_random)

    #back to the temporal domain
    colored_noise = np.fft.irfft(colored_fft, n=n_samples)
    
    return gwpyTimeSeries(colored_noise, t0=data.t0, dt=data.dt, unit=data.unit)

def transform_to_obspy(list_strain, stations, event_times=None):
    '''
    Convert detector strain time series into an ObsPy Stream.
    Each input time series is converted into an ObsPy Trace and assigned
    the corresponding station metadata and optional event time.
    '''
    
    stream = Stream()

    if event_times is None:
        event_times = [None] * len(list_strain)

    for strain, station, event_time in zip(list_strain, stations, event_times):
        starttime = UTCDateTime(float(strain.t0.value))

        header = {
            "station": station,
            "sampling_rate": strain.sample_rate.value,
            "starttime": starttime
        }
        if event_time is not None:
            header["event_time"] = event_time - float(strain.t0.value)

        tr = Trace(data=strain.value, header=header)
        stream.append(tr)

    return stream

def preprocessing(hdata, detector, f1=35, f2=350):
    '''
    Preprocess gravitational-wave strain data from a detector.
    The procedure includes whitening, glitch suppression, removal of
    instrumental spectral lines using notch filters, and bandpass filtering.
    One second is removed from each edge to limit filtering artefacts.

    '''
    hdata = hdata.copy()
    #Management of missing and infinite values
    hdata.value[~np.isfinite(hdata.value)] = 0.0
    if np.all(hdata.value == 0):
        raise ValueError(f"Detector {detector} has no valid data in this window.")

    #instrumental spectral lines
    if detector == "V1":
        notch_lines = (50, 100, 150, 200)
    else:
        notch_lines = (60, 120, 180)

    
    # 1.Whitening
    hfilt = hdata.whiten(fftlength=4, overlap=2)

    # 2.Gating
    hfilt = hfilt.gate(tzero=0.05, tpad=0.05, threshold=8)

    # 3.Notches and bandpass
    for line in notch_lines:
        if f1 < line < f2:  # inutile de filtrer une raie hors de la bande [f1, f2]
            hfilt = hfilt.notch(line)
    hfilt = hfilt.bandpass(f1, f2)

    # 4.Cut 1s at each end
    hfilt = hfilt.crop(*hfilt.span.contract(1))
    hdata_crop = hdata.crop(*hdata.span.contract(1))

    return hdata,hfilt
def covariance_spec_width(label,stream,f1,f2,window_duration_sec = 0.05,window_step_sec = 0.025,average = 6,average_step=1,plot=True,save=False):
    '''
    Compute the temporal evolution of the covariance spectral width.
    Covariance matrices are calculated over sliding time windows using
    Covseisnet. Their spectral width is then evaluated and averaged
    over the selected frequency band to obtain a time-dependent indicator
    of the coherence between detector signals.
    '''

    #Computation of covariance matrix
    times, frequencies, covariances = csn.covariancematrix.calculate(
        stream,
        window_duration_sec,
        average,
        average_step,
        window_step_sec=window_step_sec
        )

    try:
        event_time=stream[0].stats.event_time
    except:
        event_time = None

    #Extraction of spectral width
    spectral_width = covariances.coherence(kind="spectral_width")

    #Getting a new time and frequency serie that is centered on 0
    times_center = 0.5 * (times[:-1] + times[1:])
    frequencies_center = 0.5 * (frequencies[:-1] + frequencies[1:])

    if plot==True:
        fig, ax = plt.subplots(figsize=(12, 5),constrained_layout=True)

        img = ax.pcolormesh(
            times_center,
            frequencies_center,
            spectral_width.T,
            shading="auto",
            rasterized=True,
            cmap="viridis_r"
    )
        if event_time:
            ax.axvline(
            event_time,
            color="red",
            linestyle="dotted",
            label=label)


        ax.set_ylim(f1,f2)

        ax.set_xlabel("Time since beginning of data (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"Covariance matrix spectral width for {label}")

        plt.colorbar(img,ax=ax).set_label("Spectral width")
        ax.legend()
        plt.show()
        if save == True :
            fig.savefig(f"{label}_cov.png", dpi=300, bbox_inches="tight")

    #Setting a frequency window
    freq_mask = ((frequencies_center >= f1) & (frequencies_center <= f2))

    #Computing the mean only in the selected frequency window
    spec_mean = np.nanmean(spectral_width[:, freq_mask],axis=1)

    if plot==True:
        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(times_center,spec_mean,linewidth=1.5,)

        ax.set_xlabel("Time since beginning of data (s)")
        ax.set_ylabel(f"Mean spectral width ({f1}-{f2} Hz)")
        ax.set_title("Temporal evolution of spectral width")

        ax.legend()
        ax.grid()
        plt.show()

        if save==True:
            fig.savefig(f"{label}_spec.png", dpi=300, bbox_inches="tight")

    return  times, frequencies, covariances, spec_mean 

def get_candidate_times(spec_mean, times, window_step_sec=0.025, threshold=0.37):
    '''
    Identify potential gravitational-wave event times from spectral width.
    Local minima of the mean spectral width are detected and retained
    when they fall below the specified threshold. A minimum time
    separation is imposed to avoid selecting multiple nearby candidates.
    '''
    times_center = 0.5 * (times[:-1] + times[1:])
    y = -np.asarray(spec_mean, dtype=float)
    y[~np.isfinite(y)] = -np.inf
    y_padded = np.pad(y, pad_width=1, mode="constant", constant_values=-np.inf)

    #Get the local minima below a threshold
    peaks_padded, _ = find_peaks(
        y_padded,
        height=-threshold,
        distance=max(1, int(0.2 / window_step_sec))
    )
    peaks = peaks_padded - 1
    return times_center[peaks]

def get_cross_correlation(stream, times, covariances, sampling_rate, t_event, plot=True,outfile=None):
    '''
    Estimate relative arrival-time delays between detector pairs.
    Cross-correlations are computed from the covariance matrices.
    The algorithm searches for correlation peaks near the candidate
    event time and uses their Hilbert envelopes to identify the peak
    positions and estimate the corresponding GPS arrival times.
    '''
    #Getting the cross-correlation matrices
    lags, correlations = csn.correlationmatrix.cross_correlation(covariances, sampling_rate)
    
    search_window = 0.15
    t0 = stream[0].stats.starttime
    
    #Getting the name of the pairs of stations
    stations = [tr.stats.station for tr in stream]
    pairs = list(combinations(stations, 2))
    n_pairs = correlations.shape[2]

    #time and lag vectors
    times_center = 0.5 * (times[:-1] + times[1:])
    lag_mask = (lags >= -0.03) & (lags <= 0.03)
    lags_phys = lags[lag_mask]

    time_mask = (times_center >= t_event - search_window) & (times_center <= t_event + search_window)
    times_search = times_center[time_mask]

    #case when there is no candidate
    if len(times_search) == 0:
        return [], [], False, False

    lag_list = []
    gps_list = []
    results = []
    for i in range(n_pairs):
        pair_name = f"{pairs[i][0]} - {pairs[i][1]}" if i < len(pairs) else f"Paire {i}"
        #Computing the Hilbert enveloppe and getting its maxima
        full_envelope = np.abs(hilbert(correlations[:, :, i], axis=1))
        corr_search = correlations[time_mask][:, lag_mask, i]
        env_search = full_envelope[time_mask][:, lag_mask]

        idx_t_sub, idx_lag = np.unravel_index(np.argmax(env_search), env_search.shape)

        peak_time = times_search[idx_t_sub]
        peak_lag = lags_phys[idx_lag]
        peak_envelope = env_search[idx_t_sub, idx_lag]
        peak_value = corr_search[idx_t_sub, idx_lag]
        peak_gps = float(t0) + peak_time

        lag_list.append(peak_lag)
        gps_list.append(peak_gps)
        results.append((pair_name, idx_t_sub, peak_time, peak_lag, peak_envelope, peak_value, peak_gps, corr_search, env_search))

    # FOUR CRITERIA
    # 1.Physical travel time (L1-H1 <= 15 ms, and V1 <= 30 ms)
    lag_check = (np.abs(lag_list[0]) <= 0.015) and (np.abs(lag_list[1]) <= 0.03) and (np.abs(lag_list[2]) <= 0.03)
    
    # 2.Triangular closing (L1-H1 + H1-V1 - L1-V1 == 0 with 3.5 ms uncertainty)
    closure_error_ms = (lag_list[0] + lag_list[2] - lag_list[1]) * 1000
    closure_error_check = np.abs(closure_error_ms) <= 3.5

    # 3.Temporal coincidence between each pair (max lag < 50 ms)
    time_coincidence_check = (np.max(gps_list) - np.min(gps_list)) <= 0.05

    # 4.Minimal amplitude of L1-H1 (> 15 to reject noise)
    snr_check = max(r[4] for r in results) >= 15.0

    is_valid = lag_check and closure_error_check and time_coincidence_check and snr_check

    if plot and is_valid:
        print(f"\nTriangular closing error (L1-H1 + H1-V1 - L1-V1) : {closure_error_ms:.3f} ms")
        fig, axs = plt.subplots(n_pairs, 2, figsize=(15, 3.5 * n_pairs), squeeze=False)

        for i, (pair_name, idx_t_sub, peak_time, peak_lag, peak_envelope, peak_value, peak_gps, corr_search, env_search) in enumerate(results):
            ax_map = axs[i, 0]
            img = ax_map.pcolormesh(
                times_center, lags, correlations[:, :, i].T,
                shading="auto", rasterized=True, cmap="RdBu_r"
            )
            ax_map.plot(peak_time, peak_lag, "ko", markersize=6, label="Max enveloppe")
            ax_map.set_title(f"Cross-Correlation {pair_name} (2D)")
            ax_map.set_ylabel("Lags (s)")
            ax_map.set_ylim(peak_lag - 0.01, peak_lag + 0.01)
            ax_map.set_xlim(peak_time - 1, peak_time + 1)
            ax_map.legend(loc="upper right")
            plt.colorbar(img, ax=ax_map, label="Correlation")

            ax_env = axs[i, 1]
            ax_env.plot(lags_phys * 1000, corr_search[idx_t_sub, :], color="steelblue", alpha=0.7, label="Corrélation brute")
            ax_env.plot(lags_phys * 1000, env_search[idx_t_sub, :], color="crimson", linewidth=2, label="Enveloppe (Hilbert)")
            ax_env.axvline(peak_lag * 1000, color="black", linestyle="--", linewidth=1, label=f"Pic : {peak_lag * 1000:.2f} ms")
            ax_env.set_title(f"{pair_name} — Coupe à t = {peak_time:.2f} s")
            ax_env.set_ylabel("Amplitude")
            ax_env.grid(True, alpha=0.3)
            ax_env.legend(loc="upper right")

            print(f"\nCorrelation {i} ({pair_name})")
            print(f"Peak detected at t = {peak_time:.3f} s (GPS : {peak_gps:.3f})")
            print(f"Corresponding lag : {peak_lag * 1000:.3f} ms")
            print(f"Enveloppe amplitude : {peak_envelope:.3f} (Raw correlation : {peak_value:.3f})")

        axs[-1, 0].set_xlabel("Time since beginning of data (s)")
        axs[-1, 1].set_xlabel("Lags (ms)")
        plt.tight_layout()
        plt.show()

        if outfile:
            fig.savefig(outfile, dpi=300, bbox_inches="tight")


    return lag_list, gps_list, lag_check, is_valid


def detection(label,strain_h1, strain_l1, strain_v1, f1=50, f2=250, threshold=0.36,save=False):
    plt.close("all")
    '''
    Search for gravitational-wave candidates in three-detector strain data.
    The data are preprocessed and divided into overlapping time windows.
    Covariance spectral width is computed in each window to identify
    candidate events. Cross-correlations are then used to estimate
    arrival-time delays and check their consistency across detectors.
    '''

    #PREPROCESSING
    sampling_rate = strain_h1.sample_rate.value
    _,h1_clean = preprocessing(strain_h1, "H1", f1=f1, f2=f2)
    _,l1_clean = preprocessing(strain_l1, "L1", f1=f1, f2=f2)
    _,v1_clean = preprocessing(strain_v1, "V1", f1=f1, f2=f2)

    #Parameters
    t_start, t_end = h1_clean.span
    step = 2.0
    win_len = 4.0
    detections = []

    for t in np.arange(t_start, t_end - win_len + 1e-6, step):
        #Subwindow of the stream
        sub_stream = transform_to_obspy(
            [l1_clean.crop(t, t + win_len), h1_clean.crop(t, t + win_len), v1_clean.crop(t, t + win_len)],
            ["L1", "H1", "V1"]
        )

        #COVARIANCE MATRIX
        times, frequencies, covariances, spec_mean = covariance_spec_width(
            label,
            sub_stream, f1=f1, f2=f2,
            window_duration_sec=0.05, window_step_sec=0.025, average=6, average_step=1, plot=False,save=save
        )

        #Selecting PEAK TIMES in the mean spectral width
        candidate_times = get_candidate_times(spec_mean, times, window_step_sec=0.025, threshold=threshold)
        if len(candidate_times) > 0:
            for t_event in candidate_times:
                t_gps_est = float(sub_stream[0].stats.starttime) + t_event
                
                #Just to make sure we don't detect the same event two times
                is_duplicate = any(abs(t_gps_est - d[0][0]) < 0.5 for d in detections)

                outfile_corr = f"{label}_corr.png" if (save and not is_duplicate) else None

                #CROSS-CORRELATION
                lag_list, gps_list, lag_check, is_valid = get_cross_correlation(
                    sub_stream, times, covariances, sampling_rate, t_event, plot=(not is_duplicate), outfile=outfile_corr
                )
                
                if is_valid and not is_duplicate:
                    #Just to generate the plot of the covariance matrix of the detected event
                    covariance_spec_width(
                        label, sub_stream, f1=f1, f2=f2,
                        window_duration_sec=0.05, window_step_sec=0.025, average=6, average_step=1,
                        plot=True, save=save
                    )
                    detections.append((gps_list, lag_list))
                    print(f"Candidate detected at gps time {gps_list[0]:.3f} s with lags = {[round(x*1000, 2) for x in lag_list]} ms")

    if len(detections)==0:
        print("No detection.")
    return detections

def get_strain(name, t0,duration=32):
    '''
    Load or download gravitational-wave strain data from three detectors.
    The function first checks whether the corresponding H1, L1 and V1
    data files are available locally. If not, it retrieves the data
    from the GWOSC database and saves them for future use.
    '''
    files = {
        "H1": f"{name}_{duration}s_H1.hdf5",
        "L1": f"{name}_{duration}s_L1.hdf5",
        "V1": f"{name}_{duration}s_V1.hdf5"
    }

    #Check if the data is already downoaded
    if all(os.path.exists(f) for f in files.values()):
        true_strain_h1 = gwpyTimeSeries.read(files["H1"])
        true_strain_l1 = gwpyTimeSeries.read(files["L1"])
        true_strain_v1 = gwpyTimeSeries.read(files["V1"])
        print("Data loaded from local files")

    #Donwload the data
    else:
        center = int(t0)  # -- Round GPS time to nearest second
        true_strain_h1 = gwpyTimeSeries.fetch_open_data("H1", center - duration/2, center + duration/2, cache=True)
        true_strain_l1 = gwpyTimeSeries.fetch_open_data("L1", center - duration/2, center + duration/2, cache=True)
        true_strain_v1 = gwpyTimeSeries.fetch_open_data("V1", center - duration/2, center + duration/2, cache=True)

        true_strain_h1.write(files["H1"], overwrite=True)
        true_strain_l1.write(files["L1"], overwrite=True)
        true_strain_v1.write(files["V1"], overwrite=True)
        print("Data downloaded")

    return true_strain_h1, true_strain_l1, true_strain_v1


