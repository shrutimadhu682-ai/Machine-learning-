
from pathlib import Path
from math import gcd

import numpy as np
import wfdb

from scipy.signal import (
    butter,
    sosfiltfilt,
    iirnotch,
    filtfilt,
    savgol_filter,
    resample_poly
)
from scipy.spatial.distance import cdist

from PIL import Image
import matplotlib


# --------------------------------------------------
# 1. FOLDER SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = (
    BASE_DIR
    / "data"
    / "mimic-iv-ecg-demo"
    / "mimic-iv-ecg-demo-0.1"
    / "files"
)

OUTPUT_DIR = BASE_DIR / "RP_Images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. RECURRENCE PLOT CONFIGURATION
# --------------------------------------------------

TARGET_FS = 250

HP_CUTOFF = 0.5
HP_ORDER = 2

LP_CUTOFF = 100
LP_ORDER = 4

NOTCH_FREQUENCIES = [50, 60]
NOTCH_Q = 35

SG_WINDOW = 11
SG_POLYORDER = 1

EMBEDDING_DIMENSION = 3
TIME_DELAY = 4

IMAGE_SIZE = (224, 224)


# --------------------------------------------------
# 3. DOWNSAMPLE ECG TO 250 Hz
# --------------------------------------------------

def downsample_ecg(ecg, original_fs):

    if original_fs == TARGET_FS:
        return ecg

    common = gcd(int(original_fs), TARGET_FS)

    up = TARGET_FS // common
    down = int(original_fs) // common

    ecg = resample_poly(ecg, up, down)

    return ecg


# --------------------------------------------------
# 4. ECG PREPROCESSING
# --------------------------------------------------

def preprocess_ecg(ecg, fs):

    ecg = np.asarray(ecg, dtype=np.float64)

    # High-pass filter: 0.5 Hz, order 2
    hp_sos = butter(
        HP_ORDER,
        HP_CUTOFF,
        btype="highpass",
        fs=fs,
        output="sos"
    )

    ecg = sosfiltfilt(hp_sos, ecg)

    # Low-pass filter: 100 Hz, order 4
    lp_sos = butter(
        LP_ORDER,
        LP_CUTOFF,
        btype="lowpass",
        fs=fs,
        output="sos"
    )

    ecg = sosfiltfilt(lp_sos, ecg)

    # Notch filters: 50 Hz and 60 Hz
    for frequency in NOTCH_FREQUENCIES:

        b, a = iirnotch(
            w0=frequency,
            Q=NOTCH_Q,
            fs=fs
        )

        ecg = filtfilt(b, a, ecg)

    # Savitzky-Golay smoothing
    ecg = savgol_filter(
        ecg,
        window_length=SG_WINDOW,
        polyorder=SG_POLYORDER
    )

    # Per-signal Z-score normalization
    mean = np.mean(ecg)
    std = np.std(ecg)

    if std == 0:
        raise ValueError("ECG signal has zero standard deviation.")

    ecg = (ecg - mean) / std

    return ecg


# --------------------------------------------------
# 5. TIME-DELAY EMBEDDING
# --------------------------------------------------

def time_delay_embedding(ecg):

    m = EMBEDDING_DIMENSION
    tau = TIME_DELAY

    number_of_vectors = len(ecg) - (m - 1) * tau

    if number_of_vectors <= 0:
        raise ValueError("ECG signal is too short for embedding.")

    embedded = np.array([
        ecg[i : i + m * tau : tau]
        for i in range(number_of_vectors)
    ])

    return embedded


# --------------------------------------------------
# 6. GENERATE RECURRENCE PLOT
# --------------------------------------------------

def generate_recurrence_plot(ecg):

    # Create embedded vectors
    embedded = time_delay_embedding(ecg)

    # Calculate Euclidean distance matrix
    distance_matrix = cdist(
        embedded,
        embedded,
        metric="euclidean"
    )

    # Sigma = standard deviation of distance matrix
    sigma = float(np.std(distance_matrix))

    if sigma == 0:
        raise ValueError("Distance matrix has zero standard deviation.")

    # MIMIC-style RP formula
    rp = 1.0 - np.exp(
        -(distance_matrix ** 2) / (2.0 * sigma ** 2)
    )

    # Turbo colormap; no reversal or image inversion
    turbo_colormap = matplotlib.colormaps["turbo"]

    rgb_image = turbo_colormap(rp)[:, :, :3]

    rgb_image = (rgb_image * 255).astype(np.uint8)

    # Convert to RGB image and resize
    image = Image.fromarray(rgb_image, mode="RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    return image


# --------------------------------------------------
# 7. PROCESS ONE ECG RECORD
# --------------------------------------------------

def process_record(header_path):

    record_path = header_path.with_suffix("")

    try:

        # Read ECG record
        record = wfdb.rdrecord(str(record_path))

        # Find Lead II
        lead_names = [name.strip().upper() for name in record.sig_name]

        if "II" not in lead_names:
            print(f"Skipping: Lead II not found in {header_path.name}")
            return

        lead_index = lead_names.index("II")

        ecg = record.p_signal[:, lead_index]

        # Original sampling frequency
        original_fs = float(record.fs)

        # Convert to 250 Hz
        ecg = downsample_ecg(ecg, original_fs)

        # Apply preprocessing
        ecg = preprocess_ecg(ecg, TARGET_FS)

        # Generate RP image
        rp_image = generate_recurrence_plot(ecg)

        # Save image
        patient_id = header_path.parent.parent.name
        study_id = header_path.parent.name
        record_id = header_path.stem

        filename = f"{patient_id}_{study_id}_{record_id}.png"

        output_path = OUTPUT_DIR / filename

        rp_image.save(output_path, format="PNG")

        print(f"Saved: {filename}")

    except Exception as error:

        print(f"Error processing {header_path}: {error}")


# --------------------------------------------------
# 8. PROCESS ALL ECG RECORDS
# --------------------------------------------------

def main():

    header_files = list(INPUT_DIR.rglob("*.hea"))

    print("Total ECG records found:", len(header_files))

    for index, header_path in enumerate(header_files, start=1):

        print(f"\nProcessing {index}/{len(header_files)}")

        process_record(header_path)

    print("\nAll records processed!")
    print("RP images saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
