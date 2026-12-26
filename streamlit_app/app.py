# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 13:52:41 2026

@author: Clémence Georges
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sc
import streamlit as st
from astropy.coordinates import EarthLocation
from astropy.time import Time
import astropy.units as u
from scipy.constants import c

mpl.rcParams["axes.formatter.use_mathtext"] = False
mpl.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="Simulation Ondes Gravitationnelles", layout="wide")
st.title("Signal gravitationnel mesuré par les trois détecteurs")

# ==================================================
# 1. COLLE TES FONCTIONS ICI (NumPy / SciPy / Astropy)
# ==================================================
#Coordinates of the three detectors (lat,lon) in degrees
def get_xyz(location):
    '''
    Extract the geocentric Cartesian coordinates of a detector location.
    '''
    xyz = location.to_geocentric()
    return np.array([coord.to_value(u.m) for coord in xyz])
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

    montee = (tf-t+eps)**(-0.25)

    t2_taper = 2/f0
    
    taper_debut = planck_taper(t,t1=0,t2=t2_taper)
    taper_fin = 1/(1+np.exp(k*(t-(tf-0.015))))
    
    amplitude = montee*taper_debut*taper_fin
    amplitude = amplitude/np.max(amplitude)
    amplitude *=10**(-20)

    phase_plus = sc.chirp(t,f0,tf,f1, 'hyperbolic',phi=0)
    phase_cross = sc.chirp(t,f0,tf,f1, 'hyperbolic',phi=-90)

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

    s_x = np.cos(delta)*np.cos(alpha-theta_G)
    s_y = np.cos(delta)*np.sin(alpha-theta_G)
    s_z = np.sin(delta)
    
    s_terre = np.array([s_x,s_y,s_z])

    theta_hat = np.array([np.sin(delta)*np.cos(phi), np.sin(delta)*np.sin(phi), -np.cos(delta)])
    phi_hat = np.array([-np.sin(phi), np.cos(phi), 0.0])

    p = theta_hat*np.cos(psi) + phi_hat*np.sin(psi) 
    q = -theta_hat*np.sin(psi) + phi_hat*np.cos(psi) 

    D = 0.5*(np.outer(u_arm, u_arm) - np.outer(v_arm, v_arm))
    e_plus = np.outer(p, p) - np.outer(q, q) 
    e_cross = np.outer(p, q) + np.outer(q, p) 

    F_plus = np.sum(D* e_plus) 
    F_cross = np.sum(D* e_cross)
    return F_plus, F_cross

def projection(det_name, t, h_plus,h_cross,alpha,delta,psi,date):
    '''
    Project the gravitational-wave polarizations onto a detector.
    Combines the plus and cross polarizations using the antenna response
    factors of the selected detector to obtain the measured strain.
    '''
    F_p,F_c = get_antenna_pattern(det_name,alpha,delta,psi,date)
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

    b = det2['pos']-det1['pos']

    s_x = np.cos(delta)*np.cos(alpha-theta_G)
    s_y = np.cos(delta)*np.sin(alpha-theta_G)
    s_z = np.sin(delta)
    
    s_terre = np.array([s_x,s_y,s_z])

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



# ==================================================
# 2. INTERFACE UTILISATEUR (SLIDERS)
# ==================================================
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Source gravitationnelle")
    tf = st.slider("Durée (s)", min_value=0.1, max_value=2.0, value=0.5, step=0.05)
    f0 = st.slider("f0 (Hz)", min_value=20, max_value=200, value=35, step=5)
    f1 = st.slider("f1 (Hz)", min_value=200, max_value=1500, value=500, step=10)
    inclination = st.slider("Inclinaison (°)", min_value=0.0, max_value=180.0, value=30.0, step=5.0)

with col2:
    st.subheader("Position et orientation")
    alpha = st.slider("RA (°)", min_value=0, max_value=360, value=180, step=5)
    delta = st.slider("DEC (°)", min_value=-90, max_value=90, value=30, step=5)
    psi = st.slider("Psi (°)", min_value=0, max_value=180, value=0, step=5)

with col3:
    st.subheader("Date")
    date = st.text_input("Date (ISO)", value="2024-01-01T00:00:00")

# ==================================================
# 3. CALCUL ET AFFICHAGE
# ==================================================
detectors = ["H1", "L1", "V1"]
t_offset = 0.05

try:
    t, hp, hc = generate_polarizations(tf, f0, f1, np.radians(inclination))

    fig, ax = plt.subplots(figsize=(12, 5))

    for det_name in detectors:
        hdet = projection(det_name, t, hp, hc, alpha, delta, psi, date)
        t_global, hdet = add_background(
            hdet,
            size=32,
            t0=t_offset + get_travel_time("L1", det_name, alpha, delta, date),
        )
        ax.plot(t_global, hdet, label=det_name, linewidth=1)

    ax.set_xlabel("Temps (s)")
    ax.set_ylabel(r"$h_{\mathrm{det}}$")
    ax.set_title("Signal gravitationnel mesuré par les trois détecteurs")
    ax.set_xlim(0, t_offset + tf + 0.05)
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

except Exception as e:
    st.error(f"Erreur dans les paramètres (vérifie le format de la date) : {e}")
