import os
import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import librosa
import soundfile as sf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy
import scipy.signal
from scipy.stats import pearsonr, circmean, ks_2samp
from scipy.spatial import KDTree
from scipy.stats import wasserstein_distance

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ripser import ripser
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


# =========================================================
# НАСТРОЙКИ
# =========================================================

GENRE_ROOT = r"C:\Users\Operator\Desktop\вкр\GT_music"
AUDIO_ROOT = r"C:\Users\Operator\Desktop\вкр\GT_music\Audio-Datasets\GT-Music-Genre\audios"

SR = 22050
TOKEN_DURATION = 1.0
BEATS_PER_BAR = 4

TOP_K_HOLES = 3
N_FAR_POINTS = 100
N_TYPICAL_RANDOM_POINTS = 100
N_TYPICAL_CENTRAL_POINTS = 100

TDA_REFERENCE_MODE = "fps"       # "random" | "fps"
TDA_REFERENCE_POINTS = 9_999_999  # фактически все точки
TDA_RANDOM_POOL_BEFORE_FPS = 100_000
RANDOM_SEED = 42
N_PERM = None

NORMALIZE_MODE = "axis"
PCA_DIM = 30

FEATURE_TSNE_RANDOM_STATE = 42
FEATURE_TSNE_PERPLEXITY = 30

SAVE_AUDIO = True

N_JOBS_FEATURES = max(1, os.cpu_count() // 2)

KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ALL_PROFILES = []
for _shift in range(12):
    ALL_PROFILES.append(np.roll(KK_MAJOR, _shift))
    ALL_PROFILES.append(np.roll(KK_MINOR, _shift))

FEATURE_NAMES = (
    [f"chroma_{i}" for i in range(12)] +
    [f"dft_mag_{i}" for i in range(5)] +
    [f"dft_phase_{i}" for i in range(5)] +
    [f"tonnetz_{i}" for i in range(6)] +
    ["tension_dissonance", "tension_hcr", "tension_ts"] +
    [f"mfcc_{i}" for i in range(13)] +
    ["spectral_centroid", "spectral_bandwidth", "spectral_flatness"] +
    ["dynamics_rms_log", "dynamics_dr"] +
    ["rhythm_onset_mean", "rhythm_onset_std", "rhythm_beat_strength"]
)

FEATURE_GROUPS = {
    "Chroma": list(range(0, 12)),
    "DFT_mag": list(range(12, 17)),
    "DFT_phase": list(range(17, 22)),
    "Tonnetz": list(range(22, 28)),
    "Harmonic_tension": list(range(28, 31)),
    "MFCC": list(range(31, 44)),
    "Spectral": list(range(44, 47)),
    "Dynamics": list(range(47, 49)),
    "Rhythm": list(range(49, 52)),
}

FEATURE_INTERPRETATION = {
    "chroma_0": "Энергия pitch-class 0. Чем выше, тем сильнее выражен соответствующий класс высоты тона.",
    "chroma_1": "Энергия pitch-class 1.",
    "chroma_2": "Энергия pitch-class 2.",
    "chroma_3": "Энергия pitch-class 3.",
    "chroma_4": "Энергия pitch-class 4.",
    "chroma_5": "Энергия pitch-class 5.",
    "chroma_6": "Энергия pitch-class 6.",
    "chroma_7": "Энергия pitch-class 7.",
    "chroma_8": "Энергия pitch-class 8.",
    "chroma_9": "Энергия pitch-class 9.",
    "chroma_10": "Энергия pitch-class 10.",
    "chroma_11": "Энергия pitch-class 11.",
    "dft_mag_0": "Сила первой гармонической компоненты хрома-вектора; отражает грубую тональную организованность.",
    "dft_mag_1": "Сила второй гармонической компоненты хрома-вектора.",
    "dft_mag_2": "Сила третьей гармонической компоненты хрома-вектора.",
    "dft_mag_3": "Сила четвертой гармонической компоненты хрома-вектора.",
    "dft_mag_4": "Сила пятой гармонической компоненты хрома-вектора.",
    "dft_phase_0": "Фаза первой гармонической компоненты хрома; отражает ориентацию тонального паттерна.",
    "dft_phase_1": "Фаза второй гармонической компоненты хрома.",
    "dft_phase_2": "Фаза третьей гармонической компоненты хрома.",
    "dft_phase_3": "Фаза четвертой гармонической компоненты хрома.",
    "dft_phase_4": "Фаза пятой гармонической компоненты хрома.",
    "tonnetz_0": "Координата Tonnetz: положение в гармоническом пространстве.",
    "tonnetz_1": "Координата Tonnetz.",
    "tonnetz_2": "Координата Tonnetz.",
    "tonnetz_3": "Координата Tonnetz.",
    "tonnetz_4": "Координата Tonnetz.",
    "tonnetz_5": "Координата Tonnetz.",
    "tension_dissonance": "Спектральная диссонантность. Больше — более шероховатое гармоническое взаимодействие.",
    "tension_hcr": "Harmonic change rate. Больше — быстрее меняется гармония внутри фрагмента.",
    "tension_ts": "Tonal stability. Больше — фрагмент лучше согласуется с тональными профилями.",
    "mfcc_0": "Низкоуровневая тембровая компонента спектральной огибающей.",
    "mfcc_1": "Тембровая компонента.", "mfcc_2": "Тембровая компонента.",
    "mfcc_3": "Тембровая компонента.", "mfcc_4": "Тембровая компонента.",
    "mfcc_5": "Тембровая компонента.", "mfcc_6": "Тембровая компонента.",
    "mfcc_7": "Тембровая компонента.", "mfcc_8": "Тембровая компонента.",
    "mfcc_9": "Тембровая компонента.", "mfcc_10": "Тембровая компонента.",
    "mfcc_11": "Тембровая компонента.", "mfcc_12": "Тембровая компонента.",
    "spectral_centroid": "Спектральный центр тяжести. Больше — звук субъективно ярче.",
    "spectral_bandwidth": "Ширина спектра. Больше — энергия распределена шире по частотам.",
    "spectral_flatness": "Плоскостность спектра. Больше — сигнал более шумоподобный.",
    "dynamics_rms_log": "Средний лог-RMS. Отражает средний уровень громкости/энергии.",
    "dynamics_dr": "Dynamic range внутри фрагмента. Больше — сильнее перепады громкости.",
    "rhythm_onset_mean": "Средняя сила onset-энвелопы. Больше — больше атак и ритмических событий.",
    "rhythm_onset_std": "Разброс onset-энвелопы. Больше — ритм более неравномерный.",
    "rhythm_beat_strength": "Сила периодичности onset-автокорреляции. Больше — ритм более периодичен.",
}


# =========================================================
# СЛУЖЕБНОЕ
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def infer_feature_group(feature_name: str) -> str:
    for g, idxs in FEATURE_GROUPS.items():
        if feature_name in [FEATURE_NAMES[i] for i in idxs]:
            return g
    return "Unknown"


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_npy(path: str, arr: np.ndarray):
    if not path.endswith(".npy"):
        path += ".npy"
    np.save(path, arr)
    print(f"Saved: {path}, shape={arr.shape}")


def js_divergence_from_samples(x: np.ndarray, y: np.ndarray, bins: int = 30) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    vmin, vmax = min(np.min(x), np.min(y)), max(np.max(x), np.max(y))
    if vmax <= vmin:
        return 0.0
    hx, _ = np.histogram(x, bins=bins, range=(vmin, vmax), density=True)
    hy, _ = np.histogram(y, bins=bins, range=(vmin, vmax), density=True)
    hx, hy = hx + 1e-12, hy + 1e-12
    hx, hy = hx / hx.sum(), hy / hy.sum()
    m = 0.5 * (hx + hy)
    return float(0.5 * (np.sum(hx * np.log(hx / m)) + np.sum(hy * np.log(hy / m))))


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    nx, ny = len(x), len(y)
    pooled = ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2)
    return float((np.mean(x) - np.mean(y)) / np.sqrt(pooled)) if pooled > 0 else 0.0


# =========================================================
# ЗАГРУЗКА ЖАНРОВЫХ ДАННЫХ
# =========================================================

def load_genre_data(genre_dir: str, genre_name: str, pca_dim: int = None) -> Tuple[np.ndarray, List[Dict]]:
    meta_path = os.path.join(genre_dir, f"{genre_name}_mel_cloud_meta.json")
    cloud_path = os.path.join(genre_dir, f"{genre_name}_mel_cloud.npy")

    if pca_dim is not None:
        pca_path = os.path.join(genre_dir, f"{genre_name}_mel_pca_{pca_dim}d.npy")
        if os.path.exists(pca_path):
            data = np.load(pca_path).astype(np.float32)
        else:
            raise FileNotFoundError(pca_path)
    else:
        data = np.load(cloud_path).astype(np.float32)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return data, meta


def meta_list_to_df(meta: List[Dict]) -> pd.DataFrame:
    """Конвертируем JSON-meta в DataFrame с нужными колонками."""
    rows = []
    for i, m in enumerate(meta):
        rows.append({
            "global_idx": i,
            "genre": m.get("genre", ""),
            "track_id": m.get("track_id", ""),
            "file_name": m.get("file_name", ""),
            "audio_path": m.get("audio_path", None),
            "token_idx": m.get("token_idx", i),
            "start_sec": float(m.get("start_sec", 0.0)),
            "end_sec": float(m.get("end_sec", TOKEN_DURATION)),
        })
    return pd.DataFrame(rows)


# =========================================================
# НОРМАЛИЗАЦИЯ
# =========================================================

def minmax_normalize_axiswise(data: np.ndarray) -> np.ndarray:
    data = data.astype(np.float32)
    mins = np.min(data, axis=0)
    maxs = np.max(data, axis=0)
    ranges = maxs - mins
    safe = ranges.copy()
    safe[safe == 0.0] = 1.0
    norm = (data - mins) / safe
    norm[:, ranges == 0.0] = 0.0
    return norm.astype(np.float32)


def apply_normalization(data: np.ndarray, mode: str = "axis") -> Tuple[np.ndarray, str]:
    mode = mode.lower()
    if mode == "none":
        return data.astype(np.float32), ""
    if mode == "axis":
        print("Applying AXIS-WISE min-max normalization.")
        return minmax_normalize_axiswise(data), "_norm-axis"
    raise ValueError(f"Unknown normalize_mode='{mode}'")


def make_unique_rows_with_index_map(data: np.ndarray):
    unique_data, unique_indices, inverse_indices = np.unique(
        data, axis=0, return_index=True, return_inverse=True
    )
    print(f"Points: {data.shape[0]} -> {unique_data.shape[0]} after dedup")
    return unique_data.astype(np.float32), unique_indices, inverse_indices


def build_featurewise_minmax_normalized_groups(
    features_by_group: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    nonempty = [v for v in features_by_group.values() if v.size > 0]
    if not nonempty:
        return {g: v.copy() for g, v in features_by_group.items()}
    X_all = np.vstack(nonempty).astype(np.float32)
    mins = np.nanmin(X_all, axis=0)
    maxs = np.nanmax(X_all, axis=0)
    ranges = maxs - mins
    safe = ranges.copy()
    safe[safe == 0.0] = 1.0
    out = {}
    for g, X in features_by_group.items():
        if X.size == 0:
            out[g] = X.copy()
            continue
        Xn = (X.astype(np.float32) - mins) / safe
        Xn[:, ranges == 0.0] = 0.0
        out[g] = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out


# =========================================================
# РЕФЕРЕНСНОЕ ОБЛАКО ДЛЯ TDA
# =========================================================

def random_subsample_indices(n_total: int, n_take: int, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    if n_take >= n_total:
        return np.arange(n_total, dtype=int)
    return np.sort(rng.choice(n_total, size=n_take, replace=False)).astype(int)


def farthest_point_sampling(data: np.ndarray, n_samples: int, seed: int = 42) -> np.ndarray:
    n = data.shape[0]
    if n_samples >= n:
        return np.arange(n, dtype=int)
    rng = np.random.RandomState(seed)
    selected = np.empty(n_samples, dtype=int)
    selected[0] = rng.randint(0, n)
    dist2 = np.sum((data - data[selected[0]]) ** 2, axis=1)
    for i in range(1, n_samples):
        idx = int(np.argmax(dist2))
        selected[i] = idx
        dist2 = np.minimum(dist2, np.sum((data - data[idx]) ** 2, axis=1))
    return np.unique(selected)


def build_reference_cloud_for_tda(
    unique_data: np.ndarray,
    mode: str = "fps",
    n_reference_points: int = 12000,
    random_pool_before_fps: int = 100000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    n_total = unique_data.shape[0]
    if n_reference_points >= n_total:
        return unique_data.copy(), np.arange(n_total, dtype=int)
    if mode == "random":
        idx = random_subsample_indices(n_total, n_reference_points, seed=seed)
        return unique_data[idx].copy(), idx
    if mode == "fps":
        pool_idx = random_subsample_indices(n_total, min(random_pool_before_fps, n_total), seed=seed)
        fps_local = farthest_point_sampling(unique_data[pool_idx], n_reference_points, seed=seed)
        idx = np.sort(np.unique(pool_idx[fps_local]))
        return unique_data[idx].copy(), idx
    raise ValueError(f"Unknown TDA reference mode: {mode}")


# =========================================================
# TDA
# =========================================================

def get_top_h1_holes(data: np.ndarray, top_k: int = 10, n_perm: Optional[int] = None):
    print("Running ripser...")
    result = ripser(data, maxdim=1, do_cocycles=True, n_perm=n_perm)
    dgms = result["dgms"]
    cocycles = result["cocycles"]

    if len(dgms) < 2 or len(cocycles) < 2:
        return [], dgms, cocycles

    h1 = dgms[1]
    h1_cocycles = cocycles[1]

    holes = []
    for i, pair in enumerate(h1):
        birth, death = float(pair[0]), float(pair[1])
        persistence = death - birth if np.isfinite(death) else np.inf
        cyc = h1_cocycles[i] if i < len(h1_cocycles) else np.zeros((0, 3))
        vertex_indices = sorted(set(int(v) for edge in cyc for v in edge[:2])) if len(cyc) else []
        holes.append({
            "h1_index": i,
            "birth": birth,
            "death": death,
            "persistence": persistence,
            "cocycle": cyc.tolist() if hasattr(cyc, "tolist") else [],
            "vertex_indices": vertex_indices,
        })

    holes = sorted(holes, key=lambda x: x["persistence"], reverse=True)[:top_k]
    for rank, hole in enumerate(holes, start=1):
        hole["rank"] = rank
    return holes, dgms, cocycles


def map_reference_holes_to_unique_indices(holes: List[Dict], reference_to_unique_idx: np.ndarray) -> List[Dict]:
    mapped = []
    for hole in holes:
        h = dict(hole)
        h["vertex_indices_reference"] = list(h["vertex_indices"])
        h["vertex_indices"] = sorted([
            int(reference_to_unique_idx[i]) for i in h["vertex_indices"]
            if 0 <= i < len(reference_to_unique_idx)
        ])
        mapped.append(h)
    return mapped


def plot_persistence_diagram(dgm_h0: np.ndarray, dgm_h1: np.ndarray, out_path: str, max_h1_points: int = 5000):
    plt.figure(figsize=(7, 7))
    if len(dgm_h1) > max_h1_points:
        pers = dgm_h1[:, 1] - dgm_h1[:, 0]
        dgm_h1 = dgm_h1[np.argsort(pers)[::-1][:max_h1_points]]
    all_vals = []
    if len(dgm_h0):
        all_vals.extend(dgm_h0[np.isfinite(dgm_h0)].ravel().tolist())
    if len(dgm_h1):
        all_vals.extend(dgm_h1[np.isfinite(dgm_h1)].ravel().tolist())
    mx = max(all_vals) if all_vals else 1.0
    if len(dgm_h0):
        plt.scatter(dgm_h0[:, 0], dgm_h0[:, 1], s=10, label="H0", alpha=0.4)
    if len(dgm_h1):
        y = dgm_h1[:, 1].copy()
        y[~np.isfinite(y)] = mx * 1.05
        plt.scatter(dgm_h1[:, 0], y, s=10, label="H1", alpha=0.6)
    lim = mx * 1.1
    plt.plot([0, lim], [0, lim], "--", color="gray")
    plt.xlabel("Birth")
    plt.ylabel("Death")
    plt.title("Persistence diagram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_barcode(dgm_h1: np.ndarray, out_path: str, max_bars: int = 150):
    if len(dgm_h1) == 0:
        return

    dgm = dgm_h1[np.argsort(dgm_h1[:, 1] - dgm_h1[:, 0])[::-1][:max_bars]]

    n_bars = len(dgm)

    # Более компактная высота:
    # не растягиваем линейно слишком сильно при большом числе полос
    fig_height = min(max(3.5, 0.11 * n_bars + 1.2), 12)

    plt.figure(figsize=(10, fig_height))

    finite = dgm[np.isfinite(dgm[:, 1]), 1]
    finite_max = np.nanmax(finite) if len(finite) else 1.0

    for i, (b, d) in enumerate(dgm):
        x2 = d if np.isfinite(d) else finite_max * 1.05
        plt.hlines(
            y=i,
            xmin=b,
            xmax=x2,
            linewidth=1.6,
            color="black"   # один цвет для всех полос
        )

    plt.xlabel("Filtration value")
    plt.ylabel("H1 class")
    plt.title(f"H1 barcode (top {n_bars} by persistence)")

    # Компактные отступы по y
    plt.ylim(-1, n_bars)
    plt.margins(y=0.001)

    # Если полос много, подписи по y вообще не нужны
    if n_bars > 40:
        plt.yticks([])
    else:
        plt.yticks(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def print_holes_summary(holes: List[Dict], meta_df: pd.DataFrame):
    for hole in holes:
        print("-" * 100)
        print(
            f"Hole rank={hole['rank']} | h1_index={hole['h1_index']} | "
            f"birth={hole['birth']:.6f} | death={hole['death']:.6f} | "
            f"persistence={hole['persistence']:.6f}"
        )
        for idx in hole["vertex_indices"]:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx]
                print(
                    f"  idx={idx} | genre={row['genre']} | track_id={row['track_id']} | "
                    f"file={row['file_name']} | token={row['token_idx']} | "
                    f"[{row['start_sec']:.2f}, {row['end_sec']:.2f}] sec"
                )


def save_hole_metadata(holes: List[Dict], meta_df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)
    all_rows = []
    for hole in holes:
        rows = []
        for idx in hole["vertex_indices"]:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx].to_dict()
                row.update({
                    "subset_point_idx": int(idx),
                    "hole_rank": hole["rank"],
                    "hole_h1_index": hole["h1_index"],
                    "hole_birth": hole["birth"],
                    "hole_death": hole["death"],
                    "hole_persistence": hole["persistence"],
                })
                rows.append(row)
                all_rows.append(row)
        pd.DataFrame(rows).to_csv(
            os.path.join(out_dir, f"hole_{hole['rank']:02d}_points.csv"),
            index=False, encoding="utf-8-sig"
        )
    pd.DataFrame(all_rows).to_csv(
        os.path.join(out_dir, "all_holes_points.csv"),
        index=False, encoding="utf-8-sig"
    )


# =========================================================
# АУДИО
# =========================================================

def save_audio_for_holes(holes: List[Dict], meta_df: pd.DataFrame, out_dir: str,
                         sr: int = SR, add_silence_sec: float = 0.15):
    ensure_dir(out_dir)
    for hole in holes:
        hole_dir = os.path.join(out_dir, f"hole_{hole['rank']:02d}")
        fragments_dir = os.path.join(hole_dir, "fragments")
        ensure_dir(fragments_dir)
        combined = []
        silence = np.zeros(int(sr * add_silence_sec), dtype=np.float32)

        for j, idx in enumerate(hole["vertex_indices"]):
            if not (0 <= idx < len(meta_df)):
                continue
            row = meta_df.iloc[idx]
            audio_path = row.get("audio_path", None)
            if audio_path is None or pd.isna(audio_path) or not os.path.exists(str(audio_path)):
                continue
            try:
                y, _ = librosa.load(str(audio_path), sr=sr, mono=True,
                                    offset=float(row["start_sec"]),
                                    duration=float(row["end_sec"] - row["start_sec"]))
                frag_path = os.path.join(
                    fragments_dir,
                    f"{j:02d}_idx{idx}_{row['track_id']}_tok{row['token_idx']}.wav"
                )
                sf.write(frag_path, y, sr)
                combined.append(y.astype(np.float32))
                combined.append(silence)
            except Exception as e:
                warnings.warn(f"Audio failed for hole {hole['rank']} idx={idx}: {e}")

        if combined:
            merged = np.concatenate(combined)
            sf.write(os.path.join(hole_dir, f"hole_{hole['rank']:02d}_merged.wav"), merged, sr)


# =========================================================
# 52D ПРИЗНАКИ
# =========================================================

def plomp_levelt_roughness(freqs_hz: np.ndarray, amps: np.ndarray) -> float:
    freqs_hz, amps = np.asarray(freqs_hz, float), np.asarray(amps, float)
    if len(freqs_hz) < 2:
        return 0.0
    order = np.argsort(freqs_hz)
    freqs_hz, amps = freqs_hz[order], amps[order]
    rough = 0.0
    for i in range(len(freqs_hz)):
        for j in range(i + 1, len(freqs_hz)):
            f1, f2, a1, a2 = freqs_hz[i], freqs_hz[j], amps[i], amps[j]
            s = 0.24 / (0.021 * min(f1, f2) + 19.0)
            x = abs(f2 - f1)
            rough += a1 * a2 * (np.exp(-3.5 * s * x) - np.exp(-5.75 * s * x))
    return float(max(0.0, rough))


def extract_fragment_features(
    audio_path: str, rel_start: float, rel_end: float,
    sr: int = SR, hop_length: int = 512, n_fft: int = 2048,
    beats_per_bar: int = BEATS_PER_BAR,
) -> np.ndarray:
    try:
        y, sr = librosa.load(audio_path, sr=sr, mono=True,
                             offset=float(rel_start),
                             duration=float(max(0.0, rel_end - rel_start)))
    except Exception:
        return np.zeros(52, dtype=np.float32)
    if len(y) < sr // 4:
        return np.zeros(52, dtype=np.float32)

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    k_idx = np.arange(12)
    T_matrix = np.array([
        np.sin(7 * np.pi * k_idx / 6), np.cos(7 * np.pi * k_idx / 6),
        np.sin(np.pi * k_idx / 2),     np.cos(np.pi * k_idx / 2),
        np.sin(2 * np.pi * k_idx / 3), np.cos(2 * np.pi * k_idx / 3),
    ])
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
    sc = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    sb = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    sf_ = librosa.feature.spectral_flatness(S=S)[0]
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_log = np.log1p(rms)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
    frame_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)

    bar_boundaries = [
        (beat_times[i], beat_times[i + beats_per_bar - 1])
        for i in range(0, len(beat_times) - beats_per_bar + 1, beats_per_bar)
    ]
    if not bar_boundaries:
        bar_boundaries = [(0.0, librosa.get_duration(y=y, sr=sr))]

    embeddings = []
    for start_t, end_t in bar_boundaries:
        mask = (frame_times >= start_t) & (frame_times <= end_t)
        if np.sum(mask) < 2:
            continue

        c_raw = np.mean(chroma_cqt[:, mask], axis=1)
        c = c_raw / (np.sum(np.abs(c_raw)) + 1e-9)
        dft = np.fft.fft(c)
        f_k = dft[1:6]

        t_bar = np.dot(T_matrix, c)
        S_bar = np.mean(S[:, mask], axis=1)
        peaks_idx, _ = scipy.signal.find_peaks(S_bar, height=np.max(S_bar) * 0.05) if np.max(S_bar) > 0 else (np.array([], dtype=int), None)
        dissonance = plomp_levelt_roughness(freqs[peaks_idx], S_bar[peaks_idx])

        tf = np.dot(T_matrix, chroma_cqt[:, mask])
        hcr = float(np.sum(np.linalg.norm(tf[:, 1:] - tf[:, :-1], axis=0)) / (tf.shape[1] - 1)) if tf.shape[1] > 1 else 0.0

        corr_vals = []
        for p in ALL_PROFILES:
            try:
                corr_vals.append(pearsonr(c, p)[0])
            except Exception:
                corr_vals.append(np.nan)
        ts = float(np.nanmax(corr_vals)) if corr_vals else 0.0
        if np.isnan(ts):
            ts = 0.0

        mfcc_bar = np.mean(mfcc[:, mask], axis=1)
        spec_bar = np.array([np.mean(sc[mask]), np.mean(sb[mask]), np.mean(sf_[mask])])
        rms_bar = rms[mask]
        dr = float(np.log1p(np.max(rms_bar)) - np.log1p(np.min(rms_bar))) if len(rms_bar) > 0 else 0.0
        dynamics = np.array([np.mean(rms_log[mask]), dr])

        onset_bar = onset_env[mask]
        ac = librosa.autocorrelate(onset_bar, max_size=max(2, len(onset_bar) // 2))
        beat_strength = float(np.max(ac[2:] / (np.sum(ac) + 1e-9))) if len(ac) > 2 else 0.0
        rhythmic = np.array([np.mean(onset_bar), np.std(onset_bar), beat_strength])

        emb = np.concatenate([c, np.abs(f_k), np.angle(f_k), t_bar,
                               [dissonance, hcr, ts], mfcc_bar, spec_bar, dynamics, rhythmic])
        if emb.shape[0] != 52:
            emb = np.zeros(52)
        embeddings.append(emb)

    if not embeddings:
        return np.zeros(52, dtype=np.float32)

    embs = np.array(embeddings)
    track_emb = np.zeros(52, dtype=np.float32)
    ps, pe = 17, 22
    lm = np.ones(52, dtype=bool)
    lm[ps:pe] = False
    track_emb[lm] = np.mean(embs[:, lm], axis=0)
    track_emb[ps:pe] = circmean(embs[:, ps:pe], axis=0, high=np.pi, low=-np.pi)
    return np.nan_to_num(track_emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _feature_worker(args):
    point_idx, row_dict = args
    audio_path = row_dict.get("audio_path", None)
    if audio_path is None or (isinstance(audio_path, float) and np.isnan(audio_path)) or not os.path.exists(str(audio_path)):
        feat = np.zeros(52, dtype=np.float32)
    else:
        try:
            feat = extract_fragment_features(str(audio_path), float(row_dict["start_sec"]), float(row_dict["end_sec"]))
        except Exception as e:
            warnings.warn(f"Feature extraction failed for point {point_idx}: {e}")
            feat = np.zeros(52, dtype=np.float32)
    row_dict = dict(row_dict)
    row_dict["subset_point_idx"] = int(point_idx)
    return feat, row_dict


def compute_features_for_point_indices_parallel(
    point_indices: List[int], meta_df: pd.DataFrame, n_jobs: int = 4
) -> Tuple[np.ndarray, pd.DataFrame]:
    tasks = [(int(i), meta_df.iloc[int(i)].to_dict()) for i in point_indices]
    if not tasks:
        return np.zeros((0, 52), dtype=np.float32), pd.DataFrame()

    feats, rows = [], []
    if n_jobs <= 1:
        for t in tasks:
            feat, row = _feature_worker(t)
            feats.append(feat)
            rows.append(row)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(_feature_worker, t) for t in tasks]
            for fut in as_completed(futures):
                feat, row = fut.result()
                feats.append(feat)
                rows.append(row)
        rows_df = pd.DataFrame(rows).sort_values("subset_point_idx").reset_index(drop=True)
        feat_map = {int(r["subset_point_idx"]): f for r, f in zip(rows, feats)}
        feats = [feat_map[i] for i in rows_df["subset_point_idx"].tolist()]
        rows = rows_df.to_dict("records")

    return np.array(feats, dtype=np.float32), pd.DataFrame(rows)


# =========================================================
# ГРУППЫ ДЛЯ СРАВНЕНИЯ
# =========================================================

def collect_hole_indices(holes: List[Dict]) -> List[int]:
    return sorted(set(idx for hole in holes for idx in hole["vertex_indices"]))


def find_far_from_holes_points(data: np.ndarray, holes: List[Dict], n_far: int = 300):
    hole_set = set(collect_hole_indices(holes))
    non_hole = np.array([i for i in range(data.shape[0]) if i not in hole_set], dtype=int)
    if not hole_set or len(non_hole) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    tree = KDTree(data[sorted(hole_set)])
    dists, _ = tree.query(data[non_hole], k=1)
    take = min(n_far, len(non_hole))
    order = np.argsort(dists)[::-1][:take]
    return non_hole[order], dists[order]


def find_typical_non_hole_random(data: np.ndarray, holes: List[Dict], n_points: int = 300, seed: int = 42):
    hole_set = set(collect_hole_indices(holes))
    non_hole = np.array([i for i in range(data.shape[0]) if i not in hole_set], dtype=int)
    if len(non_hole) == 0:
        return np.array([], dtype=int)
    rng = np.random.RandomState(seed)
    idx = rng.choice(non_hole, size=min(n_points, len(non_hole)), replace=False)
    return np.sort(idx.astype(int))


def find_typical_non_hole_central(data: np.ndarray, holes: List[Dict], n_points: int = 300):
    hole_set = set(collect_hole_indices(holes))
    non_hole = np.array([i for i in range(data.shape[0]) if i not in hole_set], dtype=int)
    if len(non_hole) == 0:
        return np.array([], dtype=int)
    centroid = np.mean(data[non_hole], axis=0, keepdims=True)
    dists = np.linalg.norm(data[non_hole] - centroid, axis=1)
    order = np.argsort(dists)[:min(n_points, len(non_hole))]
    return non_hole[order].astype(int)


# =========================================================
# СТАТИСТИКА И МЕТРИКИ
# =========================================================

def save_feature_group_stats(features_by_group: Dict[str, np.ndarray], out_csv: str):
    rows = []
    for group_name, X in features_by_group.items():
        for j, feat_name in enumerate(FEATURE_NAMES):
            vals = X[:, j] if len(X) else np.array([np.nan])
            rows.append({
                "group": group_name, "feature": feat_name,
                "feature_group": infer_feature_group(feat_name),
                "meaning": FEATURE_INTERPRETATION.get(feat_name, ""),
                "mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)),
                "median": float(np.nanmedian(vals)),
                "q25": float(np.nanquantile(vals, 0.25)),
                "q75": float(np.nanquantile(vals, 0.75)),
                "min": float(np.nanmin(vals)), "max": float(np.nanmax(vals)),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def save_feature_group_block_stats(features_by_group: Dict[str, np.ndarray], out_csv: str):
    rows = []
    for group_name, X in features_by_group.items():
        for block_name, idxs in FEATURE_GROUPS.items():
            bv = X[:, idxs] if len(X) else np.array([[np.nan]])
            rows.append({
                "group": group_name, "feature_block": block_name,
                "mean_abs": float(np.nanmean(np.abs(bv))),
                "mean": float(np.nanmean(bv)), "std": float(np.nanstd(bv)),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def compute_pairwise_distribution_metrics(
    features_by_group: Dict[str, np.ndarray],
    comparison_pairs: List[Tuple[str, str]],
    out_csv: str
):
    rows = []
    for g1, g2 in comparison_pairs:
        X1 = features_by_group.get(g1, np.zeros((0, 52), dtype=np.float32))
        X2 = features_by_group.get(g2, np.zeros((0, 52), dtype=np.float32))
        if X1.size == 0 or X2.size == 0:
            continue
        for j, feat_name in enumerate(FEATURE_NAMES):
            x = X1[:, j][np.isfinite(X1[:, j])]
            y = X2[:, j][np.isfinite(X2[:, j])]
            if len(x) == 0 or len(y) == 0:
                continue
            try:
                ks_stat, ks_p = ks_2samp(x, y)
            except Exception:
                ks_stat, ks_p = np.nan, np.nan
            rows.append({
                "group_1": g1, "group_2": g2,
                "feature": feat_name,
                "feature_group": infer_feature_group(feat_name),
                "meaning": FEATURE_INTERPRETATION.get(feat_name, ""),
                "n_1": len(x), "n_2": len(y),
                "mean_1": float(np.mean(x)), "mean_2": float(np.mean(y)),
                "median_1": float(np.median(x)), "median_2": float(np.median(y)),
                "mean_diff": float(np.mean(x) - np.mean(y)),
                "median_diff": float(np.median(x) - np.median(y)),
                "wasserstein": float(wasserstein_distance(x, y)),
                "js_divergence": float(js_divergence_from_samples(x, y)),
                "ks_stat": float(ks_stat) if np.isfinite(ks_stat) else np.nan,
                "ks_pvalue": float(ks_p) if np.isfinite(ks_p) else np.nan,
                "cohens_d": float(cohens_d(x, y)),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def save_feature_semantics_csv(out_csv: str):
    rows = [{"feature": f, "feature_group": infer_feature_group(f),
             "meaning": FEATURE_INTERPRETATION.get(f, "")} for f in FEATURE_NAMES]
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


# =========================================================
# ВИЗУАЛИЗАЦИЯ
# =========================================================

def plot_feature_heatmap(features_by_group: Dict[str, np.ndarray], out_path: str, title: str):
    mats, names = [], []
    for g, X in features_by_group.items():
        if X.size > 0:
            mats.append(np.nanmean(X, axis=0))
            names.append(g)
    if not mats:
        return
    mat = np.vstack(mats)
    plt.figure(figsize=(18, max(4, 0.8 * len(names))))
    plt.imshow(mat, aspect='auto', cmap='coolwarm')
    plt.yticks(np.arange(len(names)), names)
    plt.xticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=90, fontsize=7)
    plt.colorbar(label='mean value')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_block_radar(features_by_group: Dict[str, np.ndarray], out_path: str, title: str):
    labels = list(FEATURE_GROUPS.keys())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist() + [0]
    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)
    for g, X in features_by_group.items():
        if X.size == 0:
            continue
        vals = [float(np.nanmean(np.abs(X[:, idxs]))) for _, idxs in FEATURE_GROUPS.items()]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=g)
        ax.fill(angles, vals, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.10), fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_feature_block_heatmaps_raw(features_by_group: Dict[str, np.ndarray], out_dir: str):
    ensure_dir(out_dir)
    for block_name, idxs in FEATURE_GROUPS.items():
        mats, names = [], []
        for g, X in features_by_group.items():
            if X.size > 0:
                mats.append(np.nanmean(X[:, idxs], axis=0))
                names.append(g)
        if not mats:
            continue
        mat = np.vstack(mats)
        feat_labels = [FEATURE_NAMES[i] for i in idxs]
        plt.figure(figsize=(max(6, 0.9 * len(idxs)), max(3, 0.7 * len(names))))
        plt.imshow(mat, aspect='auto', cmap='coolwarm')
        plt.yticks(np.arange(len(names)), names)
        plt.xticks(np.arange(len(feat_labels)), feat_labels, rotation=60, ha='right', fontsize=8)
        plt.colorbar(label='raw mean value')
        plt.title(f'Raw means: {block_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'raw_heatmap_{block_name}.png'), dpi=300)
        plt.close()


def plot_feature_block_barplots_raw(features_by_group: Dict[str, np.ndarray], out_dir: str):
    ensure_dir(out_dir)
    for block_name, idxs in FEATURE_GROUPS.items():
        valid_groups, vals_list = [], []
        for g, X in features_by_group.items():
            if X.size > 0:
                valid_groups.append(g)
                vals_list.append(np.nanmean(X[:, idxs], axis=0))
        if not vals_list:
            continue
        vals_arr = np.array(vals_list)
        feat_labels = [FEATURE_NAMES[i] for i in idxs]
        n_groups, n_feats = len(valid_groups), len(idxs)
        x = np.arange(n_feats)
        width = min(0.8 / max(n_groups, 1), 0.25)
        plt.figure(figsize=(max(8, 1.0 * n_feats), 5))
        for gi, g in enumerate(valid_groups):
            plt.bar(x + (gi - (n_groups - 1) / 2) * width, vals_arr[gi], width=width, label=g)
        plt.xticks(x, feat_labels, rotation=60, ha='right')
        plt.ylabel('raw mean value')
        plt.title(f'Raw feature means by group: {block_name}')
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'raw_barplot_{block_name}.png'), dpi=300)
        plt.close()


def plot_feature_tsne_html(
    features_by_group: Dict[str, np.ndarray],
    meta_by_group: Dict[str, pd.DataFrame],
    out_html_path: str
):
    feats, rows = [], []
    for g, X in features_by_group.items():
        meta = meta_by_group[g].reset_index(drop=True)
        for i in range(X.shape[0]):
            feats.append(X[i])
            rows.append({
                "group": g,
                "genre": meta.loc[i, "genre"] if i < len(meta) else "",
                "track_id": meta.loc[i, "track_id"] if i < len(meta) else "",
                "file_name": meta.loc[i, "file_name"] if i < len(meta) else "",
                "token_idx": int(meta.loc[i, "token_idx"]) if i < len(meta) else 0,
                "start_sec": float(meta.loc[i, "start_sec"]) if i < len(meta) else 0.0,
                "end_sec": float(meta.loc[i, "end_sec"]) if i < len(meta) else 0.0,
            })
    if not feats:
        return
    X_all = np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    perp = min(FEATURE_TSNE_PERPLEXITY, max(5, len(X_all) - 1))
    emb3d = TSNE(n_components=3, perplexity=perp, random_state=FEATURE_TSNE_RANDOM_STATE,
                 init="random", learning_rate="auto").fit_transform(X_all)
    df = pd.DataFrame(rows)
    df["tsne_x"], df["tsne_y"], df["tsne_z"] = emb3d[:, 0], emb3d[:, 1], emb3d[:, 2]
    fig = px.scatter_3d(
        df, x="tsne_x", y="tsne_y", z="tsne_z", color="group",
        hover_name="track_id",
        hover_data={"genre": True, "file_name": True, "token_idx": True,
                    "start_sec": ":.2f", "end_sec": ":.2f",
                    "tsne_x": False, "tsne_y": False, "tsne_z": False},
        title="3D t-SNE of 52D features (genre holes analysis)"
    )
    fig.update_traces(marker=dict(size=4))
    fig.write_html(out_html_path)
    print(f"Saved t-SNE HTML: {out_html_path}")


def plot_feature_distribution_single_html(
    features_by_group: Dict[str, np.ndarray],
    selected_groups: List[str],
    out_html_path: str,
    title: str,
    nbins: int = 40,
):
    nfeatures = len(FEATURE_NAMES)
    nrows = nfeatures
    subplottitles = [feat for feat in FEATURE_NAMES]

    fig = make_subplots(
        rows=nrows,
        cols=1,
        subplot_titles=subplottitles,
        vertical_spacing=0.004,
    )

    colors = px.colors.qualitative.Plotly
    group_to_color = {g: colors[i % len(colors)] for i, g in enumerate(selected_groups)}

    for j, featname in enumerate(FEATURE_NAMES):
        rowidx = j + 1
        all_vals = []
        per_group_vals = {}

        for g in selected_groups:
            X = features_by_group.get(g, np.zeros((0, nfeatures), dtype=np.float32))
            if X.size == 0 or X.shape[1] <= j:
                continue

            vals = X[:, j]
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue

            per_group_vals[g] = vals
            all_vals.append(vals)

        if not all_vals:
            continue

        all_vals = np.concatenate(all_vals)
        vmin = float(np.min(all_vals))
        vmax = float(np.max(all_vals))

        if not np.isfinite(vmin) or not np.isfinite(vmax):
            continue

        if vmax == vmin:
            eps = 1e-6 if vmin == 0 else abs(vmin) * 1e-3 + 1e-6
            vmin -= eps
            vmax += eps

        binsize = (vmax - vmin) / nbins
        xbins = dict(start=vmin, end=vmax, size=binsize)

        for g in selected_groups:
            vals = per_group_vals.get(g, None)
            if vals is None or len(vals) == 0:
                continue

            fig.add_trace(
                go.Histogram(
                    x=vals,
                    name=g,
                    legendgroup=g,
                    marker=dict(color=group_to_color[g]),
                    opacity=0.85,
                    xbins=xbins,
                    histnorm="",
                    showlegend=(j == 0),
                    hovertemplate=(
                        f"group={g}<br>"
                        f"feature={featname}<br>"
                        "bin start=%{x}<br>"
                        "count=%{y}<extra></extra>"
                    ),
                ),
                row=rowidx,
                col=1,
            )

        fig.update_xaxes(row=rowidx, col=1, tickfont=dict(size=8))
        fig.update_yaxes(row=rowidx, col=1, tickfont=dict(size=8))

    fig.update_layout(
        height=600 * nrows,
        width=1400,
        title=dict(text=title, font=dict(size=18)),
        barmode="group",
        bargap=0.08,
        bargroupgap=0.02,
        legend=dict(title="", font=dict(size=11), itemsizing="constant"),
        margin=dict(t=20, b=20, l=20, r=20),
    )

    fig.write_html(out_html_path)
    print(f"Saved HTML: {out_html_path}")


def save_per_hole_distribution_reports(
    holes: List[Dict],
    features_by_group: Dict[str, np.ndarray],
    out_dir: str
):
    ensure_dir(out_dir)

    common_groups = [
        "far_from_holes",
        "typical_non_holes_random",
        "typical_non_holes_central",
        "pooled_holes"
    ]

    def save_reports_for_groups(prefix: str, selected_groups: List[str], title_prefix: str):
        prefix_dir = os.path.join(out_dir, prefix)
        ensure_dir(prefix_dir)

        for block_name, idxs in FEATURE_GROUPS.items():
            block_feature_names = [FEATURE_NAMES[i] for i in idxs]

            tmp_feature_names = FEATURE_NAMES.copy() if isinstance(FEATURE_NAMES, list) else list(FEATURE_NAMES)

            # Временно строим только признаки одного блока
            sub_features_by_group = {}
            for g in selected_groups:
                X = features_by_group.get(g, np.zeros((0, 52), dtype=np.float32))
                if X.size > 0:
                    sub_features_by_group[g] = X[:, idxs]

            if not sub_features_by_group:
                continue

            old_feature_names = globals()["FEATURE_NAMES"]
            globals()["FEATURE_NAMES"] = block_feature_names

            out_html = os.path.join(prefix_dir, f"{prefix}_{block_name}_distributions.html")
            plot_feature_distribution_single_html(
                features_by_group=sub_features_by_group,
                selected_groups=selected_groups,
                out_html_path=out_html,
                title=f"{title_prefix}: {block_name}"
            )

            globals()["FEATURE_NAMES"] = old_feature_names

    for hole in holes:
        hole_name = f"hole_{hole['rank']:02d}"
        selected_groups = [hole_name] + [g for g in common_groups if g in features_by_group]

        save_reports_for_groups(
            prefix=hole_name,
            selected_groups=selected_groups,
            title_prefix=f"Feature distributions: {hole_name} vs non-hole groups"
        )

    pooled_groups = [
        "pooled_holes",
        "far_from_holes",
        "typical_non_holes_random",
        "typical_non_holes_central"
    ]
    pooled_groups = [g for g in pooled_groups if g in features_by_group]

    save_reports_for_groups(
        prefix="pooled_holes",
        selected_groups=pooled_groups,
        title_prefix="Feature distributions: pooled holes vs non-hole groups"
    )


# =========================================================
# ГЛАВНАЯ ФУНКЦИЯ АНАЛИЗА ОДНОГО ЖАНРА
# =========================================================

def analyze_genre_holes_deep(
    genre_dir: str,
    genre_name: str,
    top_k: int = TOP_K_HOLES,
    pca_dim: int = PCA_DIM,
    n_perm=N_PERM,
    save_audio: bool = SAVE_AUDIO,
    tda_reference_mode: str = TDA_REFERENCE_MODE,
    tda_reference_points: int = TDA_REFERENCE_POINTS,
    normalize_mode: str = NORMALIZE_MODE,
    n_far: int = N_FAR_POINTS,
    n_typical_random: int = N_TYPICAL_RANDOM_POINTS,
    n_typical_central: int = N_TYPICAL_CENTRAL_POINTS,
    n_jobs: int = N_JOBS_FEATURES,
    random_seed: int = RANDOM_SEED,
):
    print("=" * 100)
    print(f"ЖАНР: {genre_name}")

    out_dir = os.path.join(genre_dir, f"{genre_name}_TDA_3_holes")
    ensure_dir(out_dir)

    # 1. Загружаем данные
    print("1. Загружаем данные")
    raw_data, meta_list = load_genre_data(genre_dir, genre_name, pca_dim=None)
    meta_df = meta_list_to_df(meta_list)
    print(f"  Точек: {raw_data.shape[0]}, dim={raw_data.shape[1]}, треков: {meta_df['track_id'].nunique()}")

    # 2. PCA
    print(f"2. PCA -> {pca_dim}D")
    pca_data, _ = apply_pca(raw_data, pca_dim=pca_dim)
    save_npy(os.path.join(out_dir, f"{genre_name}_pca_{pca_dim}d.npy"), pca_data)

    # 3. Нормализация
    print("3. Нормализация")
    data_norm, norm_suffix = apply_normalization(pca_data, mode=normalize_mode)

    # 4. Дедупликация
    print("4. Дедупликация")
    unique_data, unique_indices, _ = make_unique_rows_with_index_map(data_norm)
    unique_meta = meta_df.iloc[unique_indices].reset_index(drop=True).copy()
    unique_meta["subset_idx"] = np.arange(len(unique_meta))
    save_npy(os.path.join(out_dir, f"unique{norm_suffix}.npy"), unique_data)
    unique_meta.to_csv(os.path.join(out_dir, "unique_metadata.csv"), index=False, encoding="utf-8-sig")

    # 5. Reference cloud для TDA
    print("5. Строим reference cloud для TDA")
    ref_data, ref_indices = build_reference_cloud_for_tda(
        unique_data, mode=tda_reference_mode,
        n_reference_points=tda_reference_points,
        random_pool_before_fps=TDA_RANDOM_POOL_BEFORE_FPS,
        seed=random_seed
    )
    print(f"  Reference: {ref_data.shape[0]} точек из {unique_data.shape[0]}")

    # 6. TDA
    print("6. TDA / ripser")
    holes_ref, dgms, _ = get_top_h1_holes(ref_data, top_k=top_k, n_perm=n_perm)
    holes = map_reference_holes_to_unique_indices(holes_ref, ref_indices)

    dgm_h0 = dgms[0] if len(dgms) > 0 else np.zeros((0, 2))
    dgm_h1 = dgms[1] if len(dgms) > 1 else np.zeros((0, 2))

    save_npy(os.path.join(out_dir, "dgm_h0.npy"), dgm_h0)
    save_npy(os.path.join(out_dir, "dgm_h1.npy"), dgm_h1)
    save_json(os.path.join(out_dir, "top_holes.json"), holes)

    plot_persistence_diagram(dgm_h0, dgm_h1, os.path.join(out_dir, "persistence_diagram.png"))
    plot_barcode(dgm_h1, os.path.join(out_dir, "barcode_h1.png"))

    if not holes:
        print("H1-дыры не найдены.")
        return

    # 7. Метадата дыр и аудио
    print("7. Сохраняем метадату дыр")
    holes_dir = os.path.join(out_dir, f"top_{top_k}_holes")
    ensure_dir(holes_dir)
    print_holes_summary(holes, unique_meta)
    save_hole_metadata(holes, unique_meta, holes_dir)

    if save_audio:
        print("  Сохраняем аудио-фрагменты дыр")
        save_audio_for_holes(holes, unique_meta, holes_dir, sr=SR)

    # 8. Группы для сравнения
    print("8. Строим группы для сравнения")
    far_indices, far_distances = find_far_from_holes_points(unique_data, holes, n_far=n_far)
    typical_rand_indices = find_typical_non_hole_random(unique_data, holes, n_points=n_typical_random, seed=random_seed)
    typical_cent_indices = find_typical_non_hole_central(unique_data, holes, n_points=n_typical_central)

    far_df = unique_meta.iloc[far_indices].copy().reset_index(drop=True)
    far_df["distance_to_nearest_hole_vertex"] = far_distances
    far_df.to_csv(os.path.join(out_dir, "far_from_holes_points.csv"), index=False, encoding="utf-8-sig")
    unique_meta.iloc[typical_rand_indices].copy().reset_index(drop=True).to_csv(
        os.path.join(out_dir, "typical_non_holes_random.csv"), index=False, encoding="utf-8-sig")
    unique_meta.iloc[typical_cent_indices].copy().reset_index(drop=True).to_csv(
        os.path.join(out_dir, "typical_non_holes_central.csv"), index=False, encoding="utf-8-sig")

    # 9. Вычисляем 52D признаки
    print("9. Вычисляем 52D признаки для всех групп")
    features_dir = os.path.join(out_dir, "features_52d")
    ensure_dir(features_dir)
    features_by_group: Dict[str, np.ndarray] = {}
    meta_by_group: Dict[str, pd.DataFrame] = {}

    # Каждая дыра отдельно
    for hole in holes:
        gname = f"hole_{hole['rank']:02d}"
        Xf, Xm = compute_features_for_point_indices_parallel(
            hole["vertex_indices"], unique_meta, n_jobs=n_jobs
        )
        features_by_group[gname] = Xf
        meta_by_group[gname] = Xm
        save_npy(os.path.join(features_dir, f"{gname}_features.npy"), Xf)
        Xm.to_csv(os.path.join(features_dir, f"{gname}_metadata.csv"), index=False, encoding="utf-8-sig")

    # Pooled holes
    Xf, Xm = compute_features_for_point_indices_parallel(
        collect_hole_indices(holes), unique_meta, n_jobs=n_jobs
    )
    features_by_group["pooled_holes"] = Xf
    meta_by_group["pooled_holes"] = Xm
    save_npy(os.path.join(features_dir, "pooled_holes_features.npy"), Xf)
    Xm.to_csv(os.path.join(features_dir, "pooled_holes_metadata.csv"), index=False, encoding="utf-8-sig")

    # Far
    Xf, Xm = compute_features_for_point_indices_parallel(
        list(map(int, far_indices)), unique_meta, n_jobs=n_jobs
    )
    features_by_group["far_from_holes"] = Xf
    meta_by_group["far_from_holes"] = Xm
    save_npy(os.path.join(features_dir, "far_from_holes_features.npy"), Xf)
    Xm.to_csv(os.path.join(features_dir, "far_from_holes_metadata.csv"), index=False, encoding="utf-8-sig")

    # Typical random
    Xf, Xm = compute_features_for_point_indices_parallel(
        list(map(int, typical_rand_indices)), unique_meta, n_jobs=n_jobs
    )
    features_by_group["typical_non_holes_random"] = Xf
    meta_by_group["typical_non_holes_random"] = Xm
    save_npy(os.path.join(features_dir, "typical_non_holes_random_features.npy"), Xf)
    Xm.to_csv(os.path.join(features_dir, "typical_non_holes_random_metadata.csv"), index=False, encoding="utf-8-sig")

    # Typical central
    Xf, Xm = compute_features_for_point_indices_parallel(
        list(map(int, typical_cent_indices)), unique_meta, n_jobs=n_jobs
    )
    features_by_group["typical_non_holes_central"] = Xf
    meta_by_group["typical_non_holes_central"] = Xm
    save_npy(os.path.join(features_dir, "typical_non_holes_central_features.npy"), Xf)
    Xm.to_csv(os.path.join(features_dir, "typical_non_holes_central_metadata.csv"), index=False, encoding="utf-8-sig")

    # 10. Семантика и статистика
    print("10. Семантика и статистика")
    save_feature_semantics_csv(os.path.join(features_dir, "feature_semantics.csv"))
    save_feature_group_stats(features_by_group, os.path.join(features_dir, "feature_stats_by_group.csv"))
    save_feature_group_block_stats(features_by_group, os.path.join(features_dir, "feature_block_stats_by_group.csv"))

    features_norm = build_featurewise_minmax_normalized_groups(features_by_group)
    save_feature_group_stats(features_norm, os.path.join(features_dir, "feature_stats_norm.csv"))
    save_feature_group_block_stats(features_norm, os.path.join(features_dir, "feature_block_stats_norm.csv"))

    # 11. Графики
    print("11. Визуализация")
    plot_feature_heatmap(
        features_norm, os.path.join(features_dir, "heatmap_norm.png"),
        title=f"[{genre_name}] Mean 52D features (normalized)"
    )
    plot_block_radar(
        features_norm, os.path.join(features_dir, "radar_norm.png"),
        title=f"[{genre_name}] 52D feature blocks comparison (normalized)"
    )
    raw_dir = os.path.join(features_dir, "raw_block_plots")
    ensure_dir(raw_dir)
    plot_feature_block_heatmaps_raw(features_by_group, raw_dir)
    plot_feature_block_barplots_raw(features_by_group, raw_dir)

    plot_feature_tsne_html(
        features_by_group, meta_by_group,
        os.path.join(features_dir, "tsne_3d.html")
    )

    # 12. Распределения по каждой оси
    print("12. Покоординатные распределения")
    dist_dir = os.path.join(features_dir, "distribution_reports")
    ensure_dir(dist_dir)
    save_per_hole_distribution_reports(holes, features_by_group, dist_dir)

    # 13. Метрики различий
    print("13. Метрики различий распределений")
    base_groups = ["far_from_holes", "typical_non_holes_random", "typical_non_holes_central"]
    comparison_pairs = []
    for hole in holes:
        hname = f"hole_{hole['rank']:02d}"
        for g in base_groups:
            if g in features_by_group:
                comparison_pairs.append((hname, g))
    for g in base_groups:
        if "pooled_holes" in features_by_group and g in features_by_group:
            comparison_pairs.append(("pooled_holes", g))

    compute_pairwise_distribution_metrics(
        features_by_group, comparison_pairs,
        os.path.join(features_dir, "feature_distribution_metrics.csv")
    )

    print(f"\nГОТОВО: {genre_name}. Результаты: {out_dir}\n")

def apply_pca(data: np.ndarray, pca_dim: int = 30) -> Tuple[np.ndarray, PCA]:
    pca = PCA(n_components=pca_dim, random_state=42)
    pca_data = pca.fit_transform(data)
    explained = float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA: {data.shape[1]}D -> {pca_dim}D, explained variance sum = {explained:.4f}")
    return pca_data.astype(np.float32), pca
 
# =========================================================
# ЗАПУСК ПО ВСЕМ ЖАНРАМ
# =========================================================

if __name__ == "__main__":
    GENRES = ('classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock')

    for genre_name in GENRES:
        genre_dir = os.path.join(GENRE_ROOT, genre_name)
        if not os.path.exists(genre_dir):
            print(f"[skip] Папка не найдена: {genre_dir}")
            continue

        analyze_genre_holes_deep(
            genre_dir=genre_dir,
            genre_name=genre_name,
            top_k=TOP_K_HOLES,
            pca_dim=PCA_DIM,
            n_perm=N_PERM,
            save_audio=SAVE_AUDIO,
        )