from __future__ import annotations

import os, io, h5py
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from tqdm import tqdm
import wfdb

import numpy as np
from datetime import datetime
from scipy.signal import resample_poly
from math import gcd
import neurokit2 as nk
from functools import partial
import matplotlib.pyplot as plt
import boto3
import warnings
warnings.filterwarnings("ignore")

MAX_WORKERS = max(1, (os.cpu_count() or 4) - 2)

META_PATH = "./physionet.org/files/mc-med/1.0.1/data/visits.csv"
WAVE_PATH = "./physionet.org/files/mc-med/1.0.1/data/waveforms/"

TARGET_LEN = 30 # 30 seconds
TARGET_FS = 100 # 100 Hz
CACHE_FILE = "saved_paired_paths.txt"
SP = "+++"

def read_meta():
    meta_file = pd.read_csv(META_PATH)
    return meta_file[["MRN", "CSN"]]


def check_exisit(fpath):
    return fpath if os.path.exists(fpath) else None


def load_cached_pairs(cache_file=CACHE_FILE):
    if not os.path.exists(cache_file):
        return None

    with open(cache_file, "r") as f:
        paired_files = [line.strip() for line in f if line.strip()]

    print(f"Loaded PAIRED {len(paired_files)} files in total")
    return paired_files


def save_cached_pairs(paired_files, cache_file=CACHE_FILE):
    with open(cache_file, "w") as f:
        f.write("\n".join(paired_files))


def find_common_dat(folder1: str, folder2: str) -> List[str] | None:
    """
    Return common .dat filenames existing in both folders.
    """
    if os.path.isdir(folder1) and os.path.isdir(folder2):
        files1 = {f for f in os.listdir(folder1) if f.endswith(".dat")}
        files2 = {f for f in os.listdir(folder2) if f.endswith(".dat")}
        common = files1 & files2
        return sorted(common)
    return None


def process_one_visit(vid) -> List[str]:
    """
    For one visit id, return full Pleth file paths whose same-name .dat file
    also exists in the sibling II folder.
    """
    vid = str(vid)
    vid_last_3 = vid[-3:]

    ppg_full_path = os.path.join(WAVE_PATH, vid_last_3, vid, "Pleth")
    ecg_full_path = os.path.join(WAVE_PATH, vid_last_3, vid, "II")

    common_files = find_common_dat(ppg_full_path, ecg_full_path)
    if not common_files:
        return []

    # return full Pleth paths, matching your old filter_folders behavior
    return [os.path.join(ppg_full_path, fname) for fname in common_files]


def find_paired(visit_ids, max_workers=MAX_WORKERS):
    cached = load_cached_pairs()
    if cached is not None:
        return cached

    paired_files = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(process_one_visit, visit_ids, chunksize=64)

        for visit_result in tqdm(results, total=len(visit_ids), desc="Finding paired files"):
            if visit_result:
                paired_files.extend(visit_result)

    print(f"Found PAIRED {len(paired_files)} files in total")
    save_cached_pairs(paired_files)

    return paired_files



def plot_ecg_ppg(ecg, ppg, fs, save_path="ecg_ppg.png", max_seconds=10):
    """
    Plot ECG and PPG on the same time axis and save to file.

    Args:
        ecg, ppg: 1D numpy arrays (same length)
        fs: sampling rate
        save_path: where to save the figure
        max_seconds: limit duration for visualization
    """

    # limit length for visualization
    max_len = int(fs * max_seconds)
    ecg = ecg[:max_len]
    ppg = ppg[:max_len]

    t = np.arange(len(ecg)) / fs

    plt.figure(figsize=(12, 4))

    # normalize for better visualization (important!)
    ecg_norm = (ecg - np.mean(ecg)) / (np.std(ecg) + 1e-8)
    ppg_norm = (ppg - np.mean(ppg)) / (np.std(ppg) + 1e-8)

    plt.plot(t, ecg_norm, label="ECG (normalized)")
    plt.plot(t, ppg_norm, label="PPG (normalized)", alpha=0.7)

    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized amplitude")
    plt.title("ECG vs PPG")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Saved plot to {save_path}")


def align_ecg_ppg_records(ecg_path, ppg_path, ecg_channel=0, ppg_channel=0):
    """
    Align two WFDB records by base_datetime, resample both to the lower fs,
    and crop to their overlapping region so they end with the same length.

    Args:
        ecg_rec: wfdb Record for ECG
        ppg_rec: wfdb Record for PPG
        ecg_channel: int or str, ECG channel index or name
        ppg_channel: int or str, PPG channel index or name

    Returns:
        dict with:
            ecg: aligned ECG signal, shape (T,)
            ppg: aligned PPG signal, shape (T,)
            fs: common sampling rate after resampling
            t0: overlap start time (datetime)
            t1: overlap end time (datetime)
            ecg_start: original ECG start datetime
            ppg_start: original PPG start datetime
            ecg_end: original ECG end datetime
            ppg_end: original PPG end datetime
    """

    def get_start_time(rec):
        if getattr(rec, "base_datetime", None) is not None:
            return rec.base_datetime
        if getattr(rec, "base_date", None) is not None and getattr(rec, "base_time", None) is not None:
            return datetime.combine(rec.base_date, rec.base_time)
        raise ValueError("Record missing base_datetime/base_date+base_time")

    def get_channel(sig, rec, ch):
        if sig.ndim == 1:
            return sig
        if isinstance(ch, str):
            idx = rec.sig_name.index(ch)
        else:
            idx = ch
        return sig[:, idx]

    def resample_to_fs(x, fs_in, fs_out):
        if fs_in == fs_out:
            return x
        fs_in_i = int(round(fs_in))
        fs_out_i = int(round(fs_out))
        if abs(fs_in - fs_in_i) > 1e-8 or abs(fs_out - fs_out_i) > 1e-8:
            raise ValueError(f"Only near-integer fs supported safely here, got {fs_in} -> {fs_out}")
        g = gcd(fs_in_i, fs_out_i)
        up = fs_out_i // g
        down = fs_in_i // g
        return resample_poly(x, up, down)


    

    try:
        ecg_rec = wfdb.rdrecord(ecg_path)
        ppg_rec = wfdb.rdrecord(ppg_path)
    except:
        return None
    
    # extract 1D signals
    ecg = get_channel(ecg_rec.p_signal, ecg_rec, ecg_channel)
    ppg = get_channel(ppg_rec.p_signal, ppg_rec, ppg_channel)

    ecg_fs = float(ecg_rec.fs)
    ppg_fs = float(ppg_rec.fs)

    ecg_start = get_start_time(ecg_rec)
    ppg_start = get_start_time(ppg_rec)

    ecg_duration = ecg_rec.sig_len / ecg_fs
    ppg_duration = ppg_rec.sig_len / ppg_fs

    ecg_end = ecg_start + np.timedelta64(int(round(ecg_duration * 1e6)), "us").astype("timedelta64[us]").tolist()
    ppg_end = ppg_start + np.timedelta64(int(round(ppg_duration * 1e6)), "us").astype("timedelta64[us]").tolist()

    # common lower fs
    target_fs = TARGET_FS # min(ecg_fs, ppg_fs) #

    # resample both to target_fs
    ecg_rs = resample_to_fs(ecg, ecg_fs, target_fs)
    ppg_rs = resample_to_fs(ppg, ppg_fs, target_fs)

    # recompute durations after resampling using original timing, not new length
    t0 = max(ecg_start, ppg_start)
    t1 = min(ecg_end, ppg_end)

    if t1 <= t0:
        return None
        
        # raise ValueError("No overlapping time region between ECG and PPG")

    # offsets in seconds from each record start to overlap start
    ecg_offset_sec = (t0 - ecg_start).total_seconds()
    ppg_offset_sec = (t0 - ppg_start).total_seconds()
    overlap_sec = (t1 - t0).total_seconds()

    # convert to sample indices at target_fs
    ecg_start_idx = int(round(ecg_offset_sec * target_fs))
    ppg_start_idx = int(round(ppg_offset_sec * target_fs))
    n_samples = int(round(overlap_sec * target_fs))

    # crop
    ecg_aligned = ecg_rs[ecg_start_idx: ecg_start_idx + n_samples]
    ppg_aligned = ppg_rs[ppg_start_idx: ppg_start_idx + n_samples]

    # final safety trim in case of 1-sample resampling mismatch
    final_len = min(len(ecg_aligned), len(ppg_aligned))
    ecg_aligned = ecg_aligned[:final_len]
    ppg_aligned = ppg_aligned[:final_len]

    if final_len == 0:
        raise ValueError("Alignment resulted in empty signals")

    return {
        "ecg": ecg_aligned,
        "ppg": ppg_aligned,
        "fs": target_fs,
        "t0": t0,
        "t1": t1,
        "ecg_start": ecg_start,
        "ppg_start": ppg_start,
        "ecg_end": ecg_end,
        "ppg_end": ppg_end,
    }
def min_max_norm(df):
    col_to_norm = df.columns[1:3]

    signal = df[col_to_norm]
    
    min_val = signal.min()
    max_val = signal.max()

    df[col_to_norm] = 2 * (signal - min_val) / (max_val - min_val) - 1

    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].astype('float16')

    return df



def process_signal(ppg, ecg):
        
    # 3. Clean the ECG signal using NeuroKit2
    cleaned_ecg = nk.ecg_clean(ecg, sampling_rate=TARGET_FS)
    cleaned_ppg = nk.ppg_clean(ppg, sampling_rate=TARGET_FS)
        
    e_qual = np.percentile(nk.ecg_quality(cleaned_ecg, sampling_rate=TARGET_FS, method='templatematch'), 15)
    p_qual = np.percentile(nk.ppg_quality(cleaned_ppg, sampling_rate=TARGET_FS, method='templatematch'), 15)

    ts = np.linspace(0, TARGET_LEN, len(cleaned_ecg), endpoint=False)
    
    df = pd.DataFrame({
        'ts': ts,
        'ppg': cleaned_ppg,
        'ecg': cleaned_ecg,
    })

    return e_qual, p_qual, min_max_norm(df)

def find_patient_id(csn, maps):
    return str(maps.loc[maps['CSN']==int(csn), 'MRN'].values[0])


def crop_into_segments(ecg, ppg, patiend_id, segment_id, fs=TARGET_FS, target_len_sec=TARGET_LEN):

    assert len(ecg) == len(ppg), "Signals must be aligned and same length"

    seg_len = int(fs * target_len_sec)
    total_len = len(ecg)

    n_segments = total_len // seg_len  # floor → non-overlapping only

    ret = []

    for i in range(n_segments):
        start = i * seg_len
        end = start + seg_len
        
        try:
            e_qual, p_qual, df = process_signal(ppg[start:end], ecg[start:end])
            second_id = f"{segment_id}{SP}window-{str(i)}{SP}{p_qual:.3f}{SP}{e_qual:.3f}"
            if e_qual >= 0.85 and p_qual >= 0.85:
                ret.append((patiend_id, second_id, df.to_numpy() ))
        except:
            pass

    
    return ret





def process_one_file(fpath, maps):
    
    ecg_rec = fpath.replace("Pleth", "II").replace('.dat', '')
    ppg_rec = fpath.replace('.dat', '')

    if (not os.path.exists(ecg_rec+'.dat')) or (not os.path.exists(ppg_rec+'.dat')):
        return None

    result = align_ecg_ppg_records(ecg_rec, ppg_rec)

    if result is None:
        return []

    ecg = result['ecg']
    ppg = result['ppg']
    fs = result['fs']

    patiend_id = find_patient_id(ecg_rec.split(os.sep)[-1].split('_')[0], maps)
    segment_id = ecg_rec.split(os.sep)[-1]
    ret = crop_into_segments(ecg, ppg, patiend_id, segment_id)
    return ret 
            


def save_h5_to_s3(all_data, shard):

    print("Creating HDF5 file in memory...")
    
    # Use io.BytesIO() to create an in-memory binary buffer
    with io.BytesIO() as h5_buffer:
        # Use h5py to write to the in-memory buffer
        with h5py.File(h5_buffer, 'w') as hf:
            # Iterate through your data and save it
            for user_id, seg_id, df in all_data:
                path = f'{"mcmed_"+user_id}/{seg_id}'
                hf.create_dataset(path, data=df)
        
        # Get the binary content from the buffer after it's been written
        buffer_to_upload = h5_buffer.getvalue()

    print(f"{shard} -- HDF5 file created successfully in memory. Uploading to S3...")

    # Upload the in-memory buffer to S3
    try:
        s3_client = boto3.client('s3')
        key = f'h.zhou/mcmed/normalized_seg-{TARGET_LEN}s/shard_{shard}_seg-{TARGET_LEN}s_{TARGET_FS}hz.h5'
        s3_client.put_object(Bucket='biomarker-study', Key=key, Body=buffer_to_upload)
        print(f"Successfully uploaded {key}.")
    except Exception as e:
        print(f"Error uploading to S3: {e}")


def parallel_process(all_files, maps):
    # Determine the number of processes to use
    n_processes = os.cpu_count()
    
    # Use ProcessPoolExecutor to read files in parallel
    with ProcessPoolExecutor(max_workers=n_processes) as executor:
        results = list(tqdm(executor.map(partial(process_one_file, maps=maps), all_files), total=len(all_files)))

    signals = []

    for ret in results: 
        if len(ret) == 0:
            continue
        signals += ret
        

    file_len = 50000
    for shard, start_idx in enumerate(range(0, len(signals), file_len)):
        save_h5_to_s3(signals[start_idx:start_idx+file_len], shard)

    print('DONE')

      

if __name__ == "__main__":
    maps = read_meta()

    CSN = maps["CSN"].values  # visit id
    MRN = maps["MRN"].values  # patient id

    paired_files = find_paired(CSN)

    parallel_process(paired_files, maps)
    
    





    