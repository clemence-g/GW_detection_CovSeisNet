# Gravitational-Wave Detection Using Seismological Array Analysis (`CovSeisNet`)

This repository contains the code, notebooks, interactive web application, and final report for my M2 STPE (Geophysics and Earth Imaging, Université Grenoble-Alpes) Computing and Data Analysis Project, supervised by Jean Soubestre and Pierre Boué.

## Overview
We adapt the seismological array covariance matrix method (`CovSeisNet`) to detect and characterize unmodeled gravitational-wave transients across the three-detector LIGO–Virgo network (H1, L1, V1).

## Repository Structure

```text
GW_detection_CovSeisNet/
├── python and notebook files/
│   ├── functions.py           # Standalone module containing only the core reusable functions
│   ├── pipeline.ipynb         # Main Jupyter notebook (synthetic simulations, preprocessing, GWOSC & GWTC-6 tests)
│   ├── pipeline.pdf           # Static PDF export of the main notebook with all outputs
│   └── pycbc_file.ipynb       # Relativistic waveform comparison using PyCBC
├── streamlit_app/
│   ├── app.py                 # Interactive Streamlit web application for waveform projection & time delays
│   └── requirements.txt       # Specific dependencies for the Streamlit app
├── Report_Georges_clémence.pdf # Final scientific project report
├── requirements.txt           # Global Python dependencies for the pipeline
└── LICENSE
```
### Reusable Functions (`functions.py`)
If you wish to reuse or import the detection and simulation routines directly in your own scripts without going through all the exploratory tests, plots, and catalog runs in `pipeline.ipynb`, a clean standalone module (`python and notebook files/functions.py`) is provided with all core functions (waveform generation, antenna patterns, phase-randomized colored noise, preprocessing, and `CovSeisNet` covariance/cross-correlation detection).

## Installation & Usage

### 1. Base dependencies
Clone the repository and install the core requirements:
```bash
git clone https://github.com
cd GW_detection_CovSeisNet
pip install -r requirements.txt
```

### 2. Optional: `PyCBC` (for `pycbc_file.ipynb`)
Because `PyCBC` relies on `LALSuite`, it is **not natively supported on Windows**. To run `pycbc_file.ipynb`, you must work on **Linux, macOS, or WSL (Windows Subsystem for Linux)** and install `pycbc` separately:
```bash
pip install pycbc
```
### 3. Interactive Streamlit App
You can access the live application directly online at [this link](https://gwdetectioncovseisnet-bafgwmiitjksjwkndgd3b5.streamlit.app/).
Alternatively, to run it locally and explore the synthetic gravitational-wave projections and inter-detector arrival delays interactively:
```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

# Acknowledgments
This work has made use of data and software obtained from the Gravitational Wave Open Science Center (GWOSC), a service of the LIGO Scientific Collaboration, the Virgo Collaboration, and KAGRA.
