# MUSOPS-BC: Estimation & Post-Processing Suite

## 1. Overview
The **MUSOPS-BC Estimation Suite** is a collection of Jupyter Notebooks and Python scripts designed to process multi-spectral data acquired by the MUSOPS-BC system. Its primary goal is the quantitative estimation of **Black Carbon (BC)** load on snow and surrogate surfaces by fusing information from **Visible (VIS)**, **Near-Infrared (NIR)**, and **Thermal (LWIR)** sensors.

The suite handles the complete pipeline from raw data cleanup to the final sigmoidal characterization of thermal evolution.

---

## 2. Processing Pipeline
The estimation logic is divided into three fundamental stages:
* **Data Consolidation:** Averaging multi-frame captures to reduce sensor noise (Gaussian noise reduction).
* **Geometric Registration:** Aligning VIS and Thermal matrices to the NIR coordinate space using pre-calibrated Homography matrices ($H$).
* **Quantitative Estimation:** Isolating the BC signal through background subtraction and applying linear/sigmoidal models for mass estimation.

---

## 3. Repository Structure
The project follows a modular notebook-based architecture for research flexibility.

```text
/musops-bc-estimation
├── 01_Pre_Processing.ipynb      # Frame averaging and noise reduction.
├── 02_Image_Registration.ipynb  # Spatial alignment (Warp Perspective).
├── 03_BC_Estimation_Logic.ipynb # Main algorithm (Background Subtraction & Threshold).
├── 04_Thermal_Evolution.ipynb   # Sigmoid fitting for heating curves.
├── calibration/                 # Calibration data.
│   ├── H_rgb_to_nir.npy         # Homography: VIS -> NIR.
│   └── H_thermal_to_nir.npy     # Homography: Thermal -> NIR.
├── outputs/                     # Generated heatmaps and 3D surfaces.
└── README.md                    # System documentation.
```

#### 3.1 Algorithm Dependency Graph
The following diagram illustrates the flow of data from raw sensor captures to the final BC concentration:

```mermaid
graph TD
    %% Input Data
    RD[(Raw Data .npy/.jpg)] --> AVG[Frame Averaging<br/>Denoising]
    
    %% Alignment
    subgraph Registration_Layer [Geometric Alignment]
        AVG --> WR[Warp Perspective]
        H[Homography Matrices<br/>.npy] --> WR
    end
    
    %% Processing
    subgraph Estimation_Logic [Signal Processing]
        WR --> BS[Background Subtraction]
        BS --> HIST[Histogram Peak Correction]
        HIST --> SEG[Morphological Segmentation]
    end
    
    %% Mathematical Models
    subgraph Models [Quantitative Models]
        SEG --> LIN[Linear Calibration<br/>BC Concentration]
        SEG --> SIG[Sigmoid Fitting<br/>Thermal Evolution]
    end
    
    %% Output
    LIN --> OUT((Final Estimation))
    SIG --> OUT
```

## 4. Key Features

### 4.1 Multi-Spectral Registration
To allow pixel-to-pixel comparisons, the system uses `cv2.warpPerspective`. This ensures that a specific Black Carbon deposit identified in the VIS spectrum matches the exact coordinates in the Thermal matrix for radiometric analysis.

### 4.2 Thermal Evolution Characterization
The suite implements a **Sigmoidal Logistic Model** to describe how BC-contaminated surfaces heat up over time:

$$f(t) = \frac{L}{1 + e^{-k(t-t_0)}} + c$$

* **L:** Total temperature increase (Saturation).
* **k:** Heating rate (Inclinación de la curva).
* **t0:** Inflection point (Tiempo crítico de calentamiento).
* **c:** Baseline temperature (Temperatura inicial).

### 4.3 3D Surface Visualization
Utiliza **Plotly** para generar mapas de intensidad 3D interactivos, permitiendo inspeccionar la distribución espacial de la carga de BC e identificar saturaciones del sensor o deposiciones no uniformes en la muestra.

---

## 4.3 Post-Processing Sequence
The logic follows a strict order to ensure data integrity during the multispectral fusion:

```mermaid
sequenceDiagram
    autonumber
    participant D as Disk (Raw Files)
    participant P as Pre-processing
    participant R as Registration
    participant E as Estimation Logic
    participant M as Math Models
    
    D->>P: Load image stacks
    P->>P: Generate Mean Reference (Denoise)
    P->>R: Send averaged frames
    R->>R: Apply Homography (Warp)
    R->>E: Subtraction & Filtering
    E->>E: Isolate BC Signal
    E->>M: Compute Ponderated Intensity
    M->>M: Apply Linear/Sigmoid Fit
    M->>D: Save Reports & Plots
```

# 5. Installation & Dependencies
This suite requires a Python 3.12+ environment. It is recommended to use a virtual environment (venv) or Conda.

# Core processing libraries
pip install numpy opencv-python matplotlib scipy

# Interactive 3D Plots
pip install plotly pandas

# Utilities & Helper tools
pip install tqdm pathlib

