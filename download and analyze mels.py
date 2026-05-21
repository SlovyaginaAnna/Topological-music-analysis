import os
import re
import json
import subprocess
import warnings
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy
import scipy.signal
import plotly.express as px

from ripser import ripser
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, circmean
from scipy.spatial import KDTree

# =========================================================
# НАСТРОЙКИ
# =========================================================

BASE_DIR = r"C:\Users\Operator\Desktop\вкр"

CSV_PATH = os.path.join(BASE_DIR, "real_songs.csv")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings_mel")
DOWNLOAD_AUDIO_DIR = os.path.join(BASE_DIR, "songs_for_holes")
RESULTS_DIR = os.path.join(BASE_DIR, "tda_random_300_full_songs_results_FULL_PIPELINE_V3")
COOKIES_PATH = os.path.join(BASE_DIR, "cookies.txt")
FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()
print(f"ffmpeg найден: {FFMPEG_PATH}")

N_RANDOM_SONGS = 300
RANDOM_SEED = 6

SR = 22050
TOKEN_DURATION = 2.0
AUDIO_CONTEXT_SEC = 8.0
BEATS_PER_BAR = 4

PCA_DIM = 30
MAX_POINTS_FOR_TDA = 12000
N_PERM = None

NORMALIZE_MODE = "axis"

TOP_K_HOLES = 10
N_FAR_POINTS = 300

FEATURE_TSNE_RANDOM_STATE = 42
FEATURE_TSNE_PERPLEXITY = 30

SAVE_AUDIO = True
YTDLP_TIMEOUT_SEC = 180

KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

ALL_PROFILES = []
for shift in range(12):
    ALL_PROFILES.append(np.roll(KK_MAJOR, shift))
    ALL_PROFILES.append(np.roll(KK_MINOR, shift))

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

# =========================================================
# СЛУЖЕБНОЕ
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[\\/*?:"<>|]', '', str(name))
    name = name.strip().replace(' ', '_')
    return name[:120]


def strip_npy_suffix(filename: str) -> str:
    return filename[:-4] if filename.endswith(".npy") else filename


def minmax_normalize_global(data: np.ndarray) -> np.ndarray:
    data = data.astype(float)
    global_min = np.min(data)
    global_max = np.max(data)
    diff = global_max - global_min
    if diff == 0.0:
        return np.zeros_like(data, dtype=float)
    return (data - global_min) / diff


def minmax_normalize_axiswise(data: np.ndarray) -> np.ndarray:
    data = data.astype(float)
    mins = np.min(data, axis=0)
    maxs = np.max(data, axis=0)
    ranges = maxs - mins
    safe_ranges = ranges.copy()
    safe_ranges[safe_ranges == 0.0] = 1.0
    norm = (data - mins) / safe_ranges
    zero_range_mask = ranges == 0.0
    if np.any(zero_range_mask):
        norm[:, zero_range_mask] = 0.0
    return norm


def apply_normalization(data: np.ndarray, normalize_mode: str = "none") -> Tuple[np.ndarray, str]:
    normalize_mode = normalize_mode.lower()
    if normalize_mode == "none":
        return data, ""
    elif normalize_mode == "global":
        print("Applying GLOBAL min-max normalization.")
        return minmax_normalize_global(data), "_norm-global"
    elif normalize_mode == "axis":
        print("Applying AXIS-WISE min-max normalization.")
        return minmax_normalize_axiswise(data), "_norm-axis"
    else:
        raise ValueError(f"Unknown normalize_mode='{normalize_mode}'")


def make_unique_rows_with_index_map(data: np.ndarray):
    unique_data, unique_indices, inverse_indices = np.unique(
        data, axis=0, return_index=True, return_inverse=True
    )
    print(f"Points: {data.shape[0]} -> {unique_data.shape[0]} after dedup")
    return unique_data, unique_indices, inverse_indices


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_npy(path: str, arr: np.ndarray):
    if not path.endswith(".npy"):
        path += ".npy"
    np.save(path, arr)
    print(f"Saved: {path}, shape={arr.shape}")

# =========================================================
# НОВОЕ: НОРМАЛИЗАЦИЯ 52D-ПРИЗНАКОВ ПОФИЧЕВО
# =========================================================

def minmax_normalize_features_per_feature(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.size == 0:
        return X.copy()

    mins = np.nanmin(X, axis=0)
    maxs = np.nanmax(X, axis=0)
    ranges = maxs - mins
    safe_ranges = ranges.copy()
    safe_ranges[safe_ranges == 0.0] = 1.0

    X_norm = (X - mins) / safe_ranges

    zero_mask = ranges == 0.0
    if np.any(zero_mask):
        X_norm[:, zero_mask] = 0.0

    X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)
    return X_norm.astype(np.float32)


def build_featurewise_minmax_normalized_groups(
    features_by_group: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    group_names = list(features_by_group.keys())
    if not group_names:
        return {}

    nonempty = [features_by_group[g] for g in group_names if features_by_group[g].size > 0]
    if not nonempty:
        return {g: features_by_group[g].copy() for g in group_names}

    X_all = np.vstack(nonempty).astype(np.float32)

    mins = np.nanmin(X_all, axis=0)
    maxs = np.nanmax(X_all, axis=0)
    ranges = maxs - mins
    safe_ranges = ranges.copy()
    safe_ranges[safe_ranges == 0.0] = 1.0

    norm_groups = {}
    for g in group_names:
        X = np.asarray(features_by_group[g], dtype=np.float32)
        if X.size == 0:
            norm_groups[g] = X.copy()
            continue
        Xn = (X - mins) / safe_ranges
        zero_mask = ranges == 0.0
        if np.any(zero_mask):
            Xn[:, zero_mask] = 0.0
        Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
        norm_groups[g] = Xn.astype(np.float32)

    return norm_groups

# =========================================================
# ЗАГРУЗКА CSV И ЭМБЕДДИНГОВ
# =========================================================

def prepare_csv_with_file_stems(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = ["youtube_id", "artist", "title"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {missing}")

    df = df.dropna(subset=["youtube_id", "artist", "title"]).copy()
    df["artist"] = df["artist"].astype(str).str.strip()
    df["title"] = df["title"].astype(str).str.strip()
    df["youtube_id"] = df["youtube_id"].astype(str).str.strip()

    df["file_stem"] = df.apply(
        lambda r: f"{sanitize_filename(r['artist'])}_{sanitize_filename(r['title'])}",
        axis=1
    )
    return df


def choose_random_embedding_files(
    embeddings_dir: str,
    n_random_songs: int,
    random_seed: int = 42
) -> List[str]:
    if not os.path.exists(embeddings_dir):
        raise FileNotFoundError(f"Папка не найдена: {embeddings_dir}")

    files = [
        os.path.join(embeddings_dir, f)
        for f in os.listdir(embeddings_dir)
        if f.lower().endswith(".npy")
    ]

    if not files:
        raise ValueError(f"В папке нет .npy файлов: {embeddings_dir}")

    rng = np.random.RandomState(random_seed)
    if len(files) <= n_random_songs:
        rng.shuffle(files)
        print(f"В папке только {len(files)} файлов .npy, берем все.")
        return files

    chosen_idx = rng.choice(len(files), size=n_random_songs, replace=False)
    chosen_files = [files[i] for i in chosen_idx]
    return chosen_files


def build_cloud_and_metadata_from_embedding_files(
    embedding_files: List[str],
    csv_df: pd.DataFrame,
    token_duration: float = TOKEN_DURATION,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    all_embs = []
    token_rows = []
    selected_tracks = []

    file_stem_to_rows = {}
    for idx, row in csv_df.iterrows():
        stem = row["file_stem"]
        file_stem_to_rows.setdefault(stem, []).append((idx, row))

    global_idx = 0
    used_song_counter = 0

    for emb_path in embedding_files:
        fname = os.path.basename(emb_path)
        stem = strip_npy_suffix(fname)
        matched = file_stem_to_rows.get(stem, [])

        if len(matched) == 0:
            print(f"[skip] Не найдена строка в CSV для файла эмбеддингов: {fname}")
            continue

        if len(matched) > 1:
            print(f"[warn] Несколько строк в CSV для {fname}, будет взята первая.")

        _, song_row = matched[0]

        try:
            embs = np.load(emb_path)
        except Exception as e:
            print(f"[skip] Ошибка чтения {fname}: {e}")
            continue

        if embs.ndim != 2:
            print(f"[skip] Ожидался 2D массив в {fname}, получено shape={embs.shape}")
            continue

        if embs.shape[0] == 0:
            print(f"[skip] Пустой массив эмбеддингов: {fname}")
            continue

        n_tokens = embs.shape[0]
        emb_dim = embs.shape[1]
        if emb_dim != 128:
            print(f"[warn] Неожиданный размер эмбеддинга в {fname}: {emb_dim}, ожидалось 128")

        used_song_counter += 1
        artist = str(song_row["artist"]).strip()
        title = str(song_row["title"]).strip()
        youtube_id = str(song_row["youtube_id"]).strip()

        selected_tracks.append({
            "selected_song_idx": used_song_counter - 1,
            "youtube_id": youtube_id,
            "artist": artist,
            "title": title,
            "file_stem": stem,
            "embedding_file": emb_path,
            "n_tokens": n_tokens,
            "embedding_dim": emb_dim,
        })

        all_embs.append(embs)

        for token_idx in range(n_tokens):
            token_rows.append({
                "global_idx": global_idx,
                "song_subset_idx": used_song_counter - 1,
                "youtube_id": youtube_id,
                "artist": artist,
                "title": title,
                "file_stem": stem,
                "file_name": f"{stem}.wav",
                "embedding_file": emb_path,
                "token_idx": token_idx,
                "start_sec": float(token_idx * token_duration),
                "end_sec": float((token_idx + 1) * token_duration),
            })
            global_idx += 1

    if not all_embs:
        raise ValueError("Не удалось собрать ни одного массива эмбеддингов.")

    all_tokens = np.vstack(all_embs).astype(np.float32)
    token_meta_df = pd.DataFrame(token_rows)
    selected_tracks_df = pd.DataFrame(selected_tracks)

    return all_tokens, token_meta_df, selected_tracks_df

# =========================================================
# PCA
# =========================================================

def apply_pca(data: np.ndarray, pca_dim: int = 30) -> Tuple[np.ndarray, PCA]:
    pca = PCA(n_components=pca_dim, random_state=42)
    pca_data = pca.fit_transform(data)
    explained = float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA: {data.shape[1]}D -> {pca_dim}D, explained variance sum = {explained:.4f}")
    return pca_data.astype(np.float32), pca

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


def plot_persistence_diagram(dgm_h0: np.ndarray, dgm_h1: np.ndarray, out_path: str, max_h1_points: int = 5000):
    plt.figure(figsize=(7, 7))

    if len(dgm_h1) > max_h1_points:
        pers = dgm_h1[:, 1] - dgm_h1[:, 0]
        order = np.argsort(pers)[::-1][:max_h1_points]
        dgm_h1 = dgm_h1[order]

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
        inf_mask = ~np.isfinite(y)
        y[inf_mask] = mx * 1.05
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

def plot_barcode(dgm_h1: np.ndarray, out_path: str, max_bars: int = 500):
    if len(dgm_h1) == 0:
        return
    order = np.argsort((dgm_h1[:, 1] - dgm_h1[:, 0]))[::-1]
    dgm = dgm_h1[order][:max_bars]

    plt.figure(figsize=(10, max(4, len(dgm) * 0.25)))
    for i, (b, d) in enumerate(dgm):
        x2 = d if np.isfinite(d) else np.nanmax(dgm[np.isfinite(dgm[:, 1]), 1]) * 1.05
        plt.plot([b, x2], [i, i], linewidth=2)

    plt.xlabel("Filtration value")
    plt.ylabel("H1 class")
    plt.title(f"H1 barcode (top {len(dgm)} by persistence)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def print_holes_summary(holes: List[Dict], meta_df: pd.DataFrame):
    for hole in holes:
        print("-" * 100)
        print(
            f"Hole rank={hole['rank']} | h1_index={hole['h1_index']} | "
            f"birth={hole['birth']:.6f} | death={hole['death']:.6f} | "
            f"persistence={hole['persistence']:.6f}"
        )
        print(f"Vertices in representative cocycle: {hole['vertex_indices']}")

        for idx in hole["vertex_indices"]:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx]
                print(
                    f"  idx={idx} | artist={row['artist']} | title={row['title']} | "
                    f"token_idx={row['token_idx']} | "
                    f"[{row['start_sec']:.2f}, {row['end_sec']:.2f}] sec"
                )


def save_hole_metadata(holes: List[Dict], meta_df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)
    for hole in holes:
        rows = []
        for idx in hole["vertex_indices"]:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx].to_dict()
                row["subset_point_idx"] = int(idx)
                row["hole_rank"] = hole["rank"]
                row["hole_h1_index"] = hole["h1_index"]
                row["hole_birth"] = hole["birth"]
                row["hole_death"] = hole["death"]
                row["hole_persistence"] = hole["persistence"]
                rows.append(row)
        out_csv = os.path.join(out_dir, f"hole_{hole['rank']:02d}_points.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

# =========================================================
# АУДИО
# =========================================================

def get_ffmpeg_executable() -> str:
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def download_audio_from_youtube(youtube_id: str, out_dir: str) -> Optional[str]:
    ensure_dir(out_dir)
    out_template = os.path.join(out_dir, f"{youtube_id}.%(ext)s")

    existing_wav = os.path.join(out_dir, f"{youtube_id}.wav")
    if os.path.exists(existing_wav):
        return existing_wav

    cmd = [
        "yt-dlp",
        f"https://www.youtube.com/watch?v={youtube_id}",
        '--ffmpeg-location', FFMPEG_PATH,
        "-x",
        "--audio-format", "wav",
        "-o", out_template,
        "--no-playlist",
    ]

    if os.path.exists(COOKIES_PATH):
        cmd.extend(["--cookies", COOKIES_PATH])

    try:
        subprocess.run(cmd, check=True, timeout=YTDLP_TIMEOUT_SEC)
    except Exception as e:
        warnings.warn(f"yt-dlp failed for {youtube_id}: {e}")
        return None

    if os.path.exists(existing_wav):
        return existing_wav

    for f in os.listdir(out_dir):
        if f.startswith(youtube_id + "."):
            return os.path.join(out_dir, f)
    return None


def load_audio_mono(audio_path: str, sr: int = SR) -> Tuple[np.ndarray, int]:
    y, sr_loaded = librosa.load(audio_path, sr=sr, mono=True)
    return y, sr_loaded


def save_audio_fragment(
    audio_path: str,
    start_sec: float,
    end_sec: float,
    out_path: str,
    sr: int = SR
):
    y, sr_loaded = load_audio_mono(audio_path, sr=sr)
    start = max(0, int(start_sec * sr_loaded))
    end = min(len(y), int(end_sec * sr_loaded))
    frag = y[start:end]
    sf.write(out_path, frag, sr_loaded)


def concat_audio_fragments(fragment_paths: List[str], out_path: str, sr: int = SR, add_silence_sec: float = 0.15):
    all_audio = []
    silence = np.zeros(int(add_silence_sec * sr), dtype=np.float32)

    for p in fragment_paths:
        if not os.path.exists(p):
            continue
        y, sr_loaded = librosa.load(p, sr=sr, mono=True)
        all_audio.append(y.astype(np.float32))
        all_audio.append(silence)

    if not all_audio:
        return

    merged = np.concatenate(all_audio)
    sf.write(out_path, merged, sr)


def ensure_audio_paths_for_point_indices(
    point_indices: List[int],
    meta_df: pd.DataFrame,
    download_audio_dir: str
) -> pd.DataFrame:
    meta_df = meta_df.copy()
    if "audio_path" not in meta_df.columns:
        meta_df["audio_path"] = None

    needed_youtube_ids = sorted(set(
        str(meta_df.iloc[i]["youtube_id"])
        for i in point_indices
        if 0 <= int(i) < len(meta_df)
    ))

    downloaded = {}
    for yid in needed_youtube_ids:
        path = download_audio_from_youtube(yid, download_audio_dir)
        downloaded[yid] = path

    for i in range(len(meta_df)):
        yid = str(meta_df.iloc[i]["youtube_id"])
        if yid in downloaded:
            meta_df.at[i, "audio_path"] = downloaded[yid]

    return meta_df


def save_audio_for_holes(
    holes: List[Dict],
    meta_df: pd.DataFrame,
    out_dir: str,
    sr: int = SR,
    add_silence_sec: float = 0.15
):
    ensure_dir(out_dir)

    for hole in holes:
        hole_dir = os.path.join(out_dir, f"hole_{hole['rank']:02d}")
        ensure_dir(hole_dir)
        fragment_paths = []

        for j, idx in enumerate(hole["vertex_indices"]):
            if not (0 <= idx < len(meta_df)):
                continue

            row = meta_df.iloc[idx]
            audio_path = row.get("audio_path", None)
            if pd.isna(audio_path) or audio_path is None or not os.path.exists(audio_path):
                continue

            frag_name = (
                f"{j:02d}_idx{idx}_"
                f"{sanitize_filename(row['artist'])}_"
                f"{sanitize_filename(row['title'])}_"
                f"tok{int(row['token_idx'])}.wav"
            )
            frag_path = os.path.join(hole_dir, frag_name)

            try:
                save_audio_fragment(
                    audio_path=audio_path,
                    start_sec=float(row["start_sec"]),
                    end_sec=float(row["end_sec"]),
                    out_path=frag_path,
                    sr=sr
                )
                fragment_paths.append(frag_path)
            except Exception as e:
                warnings.warn(f"Failed to save fragment for hole {hole['rank']} idx={idx}: {e}")

        if fragment_paths:
            merged_path = os.path.join(hole_dir, f"hole_{hole['rank']:02d}_merged.wav")
            concat_audio_fragments(fragment_paths, merged_path, sr=sr, add_silence_sec=add_silence_sec)

# =========================================================
# 52D ПРИЗНАКИ
# =========================================================

def plomp_levelt_roughness(freqs_hz: np.ndarray, amps: np.ndarray) -> float:
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    amps = np.asarray(amps, dtype=float)

    if len(freqs_hz) < 2 or len(amps) < 2:
        return 0.0

    order = np.argsort(freqs_hz)
    freqs_hz = freqs_hz[order]
    amps = amps[order]

    rough = 0.0
    for i in range(len(freqs_hz)):
        for j in range(i + 1, len(freqs_hz)):
            f1, f2 = freqs_hz[i], freqs_hz[j]
            a1, a2 = amps[i], amps[j]
            fmin = min(f1, f2)
            s = 0.24 / (0.021 * fmin + 19.0)
            x = abs(f2 - f1)
            rough += (a1 * a2) * (np.exp(-3.5 * s * x) - np.exp(-5.75 * s * x))
    return float(max(0.0, rough))


def extract_fragment_features(
    audio_path: str,
    rel_start: float,
    rel_end: float,
    sr: int = SR,
    hop_length: int = 512,
    n_fft: int = 2048,
    beats_per_bar: int = BEATS_PER_BAR,
) -> np.ndarray:
    """
    52D эмбеддинг для аудио-фрагмента [rel_start, rel_end] секунд.
    Пайплайн полностью повторяет extract_music_embedding:
    блоки: chroma (12) + DFT mag (5) + DFT phase (5) + Tonnetz (6)
           + tension (3) + MFCC (13) + spectral (3) + dynamics (2) + rhythm (3) = 52.
    """

    # ── Загружаем только нужный фрагмент ─────────────────────────────────────
    try:
        y, sr_loaded = librosa.load(
            audio_path,
            sr=sr,
            mono=True,
            offset=float(rel_start),
            duration=float(max(0.0, rel_end - rel_start))
        )
    except Exception:
        return np.zeros(52, dtype=np.float32)

    if len(y) < sr_loaded // 4:
        # Слишком короткий фрагмент — возвращаем нули, как в исходном коде
        return np.zeros(52, dtype=np.float32)

    sr = sr_loaded

    # ── Спектр, частоты, хрома ──────────────────────────────────────────────
    S_complex = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S = np.abs(S_complex)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)

    # Tonnetz-матрица как в исходном extract_music_embedding
    k_idx = np.arange(12)
    T_matrix = np.array([
        np.sin(7 * np.pi * k_idx / 6),
        np.cos(7 * np.pi * k_idx / 6),
        np.sin(np.pi * k_idx / 2),
        np.cos(np.pi * k_idx / 2),
        np.sin(2 * np.pi * k_idx / 3),
        np.cos(2 * np.pi * k_idx / 3),
    ])

    # ── Остальные frame-wise признаки ───────────────────────────────────────
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
    spectral_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    spectral_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    spectral_flatness = librosa.feature.spectral_flatness(S=S)[0]
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_log = np.log1p(rms)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    # ── Биты, фреймы, «такты» ───────────────────────────────────────────────
    _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
    frame_times = librosa.frames_to_time(
        np.arange(len(onset_env)), sr=sr, hop_length=hop_length
    )

    # Тот же способ разбиения на такты, что и в extract_music_embedding
    bar_boundaries = [
        (beat_times[i], beat_times[i + beats_per_bar - 1])
        for i in range(0, len(beat_times) - beats_per_bar + 1, beats_per_bar)
    ]

    # Если биттрекер не нашёл нормальных тактов — используем весь фрагмент
    frag_duration = librosa.get_duration(y=y, sr=sr)
    if len(bar_boundaries) == 0:
        bar_boundaries = [(0.0, frag_duration)]

    embeddings = []

    for start_t, end_t in bar_boundaries:
        # Маска фреймов внутри текущего такта
        mask = (frame_times >= start_t) & (frame_times <= end_t)
        if np.sum(mask) < 2:
            continue

        # ─ Block 1: Chroma ────────────────────────────────────────────────
        chroma_bar_raw = np.mean(chroma_cqt[:, mask], axis=1)
        c = chroma_bar_raw / (np.sum(np.abs(chroma_bar_raw)) + 1e-9)

        # ─ Blocks 2–3: DFT (по 12-мерному вектору c) ─────────────────────
        dft = np.fft.fft(c)
        f_k = dft[1:6]
        dft_mag = np.abs(f_k)
        dft_phase = np.angle(f_k)

        # ─ Block 4: Tonnetz (как в оригинале) ────────────────────────────
        t_bar = np.dot(T_matrix, c)

        # ─ Block 5: Harmonic tension ─────────────────────────────────────
        S_bar = np.mean(S[:, mask], axis=1)
        if np.max(S_bar) > 0:
            peaks_idx, _ = scipy.signal.find_peaks(
                S_bar, height=np.max(S_bar) * 0.05
            )
        else:
            peaks_idx = np.array([], dtype=int)

        dissonance = plomp_levelt_roughness(freqs[peaks_idx], S_bar[peaks_idx])

        tonnetz_frames = np.dot(T_matrix, chroma_cqt[:, mask])
        if tonnetz_frames.shape[1] > 1:
            diffs = np.linalg.norm(
                tonnetz_frames[:, 1:] - tonnetz_frames[:, :-1], axis=0
            )
            hcr = np.sum(diffs) / (tonnetz_frames.shape[1] - 1)
        else:
            hcr = 0.0

        # Корреляция с профилями Крумхансля–Кесслера
        corr_vals = []
        for p in ALL_PROFILES:
            try:
                val = pearsonr(c, p)[0]
            except Exception:
                val = np.nan
            corr_vals.append(val)
        ts = np.nanmax(corr_vals)
        if np.isnan(ts):
            ts = 0.0

        tension = np.array([dissonance, hcr, ts])

        # ─ Blocks 6–7: MFCC + spectral ───────────────────────────────────
        mfcc_bar = np.mean(mfcc[:, mask], axis=1)
        spectral_bar = np.array([
            np.mean(spectral_centroid[mask]),
            np.mean(spectral_bandwidth[mask]),
            np.mean(spectral_flatness[mask]),
        ])

        # ─ Block 8: Dynamics ─────────────────────────────────────────────
        rms_bar = rms[mask]
        if len(rms_bar) > 0:
            dr = np.log1p(np.max(rms_bar)) - np.log1p(np.min(rms_bar))
        else:
            dr = 0.0
        dynamics = np.array([np.mean(rms_log[mask]), dr])

        # ─ Block 9: Rhythm ───────────────────────────────────────────────
        onset_bar = onset_env[mask]
        ac = librosa.autocorrelate(
            onset_bar, max_size=max(2, len(onset_bar) // 2)
        )
        if len(ac) > 2:
            beat_strength = float(
                np.max(ac[2:] / (np.sum(ac) + 1e-9))
            )
        else:
            beat_strength = 0.0
        rhythmic = np.array([
            np.mean(onset_bar),
            np.std(onset_bar),
            beat_strength
        ])

        # ─ Финальный 52D вектор на такт ─────────────────────────────────
        emb = np.concatenate([
            c,
            dft_mag,
            dft_phase,
            t_bar,
            tension,
            mfcc_bar,
            spectral_bar,
            dynamics,
            rhythmic,
        ])

        if emb.shape[0] != 52:
            # На всякий случай, если что-то пошло не так
            emb = np.zeros(52)

        embeddings.append(emb)

    # ─ Агрегация по тактам как в extract_music_embedding ───────────────────
    if len(embeddings) == 0:
        return np.zeros(52, dtype=np.float32)

    embeddings = np.array(embeddings)
    track_emb = np.zeros(52, dtype=np.float32)

    phase_start, phase_end = 17, 22
    linear_mask = np.ones(52, dtype=bool)
    linear_mask[phase_start:phase_end] = False

    track_emb[linear_mask] = np.mean(embeddings[:, linear_mask], axis=0)
    track_emb[phase_start:phase_end] = circmean(
        embeddings[:, phase_start:phase_end],
        axis=0,
        high=np.pi,
        low=-np.pi,
    )

    track_emb = np.nan_to_num(track_emb, nan=0.0, posinf=0.0, neginf=0.0)
    return track_emb.astype(np.float32)


def find_far_from_holes_points(data: np.ndarray, holes: List[Dict], n_far: int = 300):
    hole_indices = sorted(set(idx for hole in holes for idx in hole["vertex_indices"]))
    non_hole_indices = np.array([i for i in range(data.shape[0]) if i not in set(hole_indices)], dtype=int)
    if len(hole_indices) == 0 or len(non_hole_indices) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    tree = KDTree(data[hole_indices])
    dists, _ = tree.query(data[non_hole_indices], k=1)
    take = min(n_far, len(non_hole_indices))
    order = np.argsort(dists)[::-1][:take]
    return non_hole_indices[order], dists[order]


def compute_features_for_point_indices(point_indices: List[int], meta_df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    rows = []
    feats = []
    for point_idx in point_indices:
        m = meta_df.iloc[int(point_idx)]
        audio_path = m.get("audio_path", None)
        if pd.isna(audio_path) or audio_path is None or not os.path.exists(audio_path):
            feat = np.zeros(52, dtype=np.float32)
        else:
            try:
                feat = extract_fragment_features(audio_path, m["start_sec"], m["end_sec"])
            except Exception as e:
                warnings.warn(f"Feature extraction failed for point {point_idx}: {e}")
                feat = np.zeros(52, dtype=np.float32)

        row = m.to_dict()
        row["subset_point_idx"] = int(point_idx)
        rows.append(row)
        feats.append(feat)

    return np.array(feats, dtype=np.float32), pd.DataFrame(rows)

# =========================================================
# СТАТИСТИКА
# =========================================================

def save_feature_group_stats(features_by_group: Dict[str, np.ndarray], out_csv: str):
    rows = []
    for group_name, X in features_by_group.items():
        for feat_idx, feat_name in enumerate(FEATURE_NAMES):
            vals = X[:, feat_idx] if len(X) else np.array([np.nan])
            rows.append({
                "group": group_name,
                "feature": feat_name,
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals)),
                "median": float(np.nanmedian(vals)),
                "q25": float(np.nanquantile(vals, 0.25)),
                "q75": float(np.nanquantile(vals, 0.75)),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def save_feature_group_block_stats(features_by_group: Dict[str, np.ndarray], out_csv: str):
    rows = []
    for group_name, X in features_by_group.items():
        for block_name, idxs in FEATURE_GROUPS.items():
            block_vals = X[:, idxs] if len(X) else np.array([[np.nan]])
            rows.append({
                "group": group_name,
                "feature_block": block_name,
                "mean_abs": float(np.nanmean(np.abs(block_vals))),
                "mean": float(np.nanmean(block_vals)),
                "std": float(np.nanstd(block_vals)),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

# =========================================================
# ВИЗУАЛИЗАЦИЯ 52D
# =========================================================

def plot_feature_heatmap(features_by_group: Dict[str, np.ndarray], out_path: str, title: str = 'Mean 52D features by group'):
    group_names = list(features_by_group.keys())
    if not group_names:
        return

    mats = []
    valid_group_names = []
    for g in group_names:
        X = features_by_group[g]
        if X.size == 0:
            continue
        mats.append(np.nanmean(X, axis=0))
        valid_group_names.append(g)

    if not mats:
        return

    mat = np.vstack(mats)
    plt.figure(figsize=(18, max(4, 0.8 * len(valid_group_names))))
    plt.imshow(mat, aspect='auto', cmap='coolwarm')
    plt.yticks(np.arange(len(valid_group_names)), valid_group_names)
    plt.xticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=90, fontsize=7)
    plt.colorbar(label='mean value')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_block_radar(features_by_group: Dict[str, np.ndarray], out_path: str, title: str = '52D feature blocks comparison'):
    labels = list(FEATURE_GROUPS.keys())
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for group_name, X in features_by_group.items():
        if X.size == 0:
            continue
        vals = []
        for _, idxs in FEATURE_GROUPS.items():
            vals.append(float(np.nanmean(np.abs(X[:, idxs]))))
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=group_name)
        ax.fill(angles, vals, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.10), fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_feature_tsne_html(features_by_group: Dict[str, np.ndarray], meta_by_group: Dict[str, pd.DataFrame], out_html_path: str):
    rows = []
    feats = []
    for group_name, X in features_by_group.items():
        meta = meta_by_group[group_name].reset_index(drop=True)
        for i in range(X.shape[0]):
            feats.append(X[i])
            rows.append({
                "group": group_name,
                "artist": meta.loc[i, "artist"] if i < len(meta) else None,
                "title": meta.loc[i, "title"] if i < len(meta) else None,
                "token_idx": int(meta.loc[i, "token_idx"]) if i < len(meta) else None,
                "start_sec": float(meta.loc[i, "start_sec"]) if i < len(meta) else None,
                "end_sec": float(meta.loc[i, "end_sec"]) if i < len(meta) else None,
            })

    if not feats:
        return

    X = np.array(feats, dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    perplexity_eff = min(FEATURE_TSNE_PERPLEXITY, max(5, len(X) - 1))
    tsne = TSNE(
        n_components=3,
        perplexity=perplexity_eff,
        random_state=FEATURE_TSNE_RANDOM_STATE,
        init="random",
        learning_rate="auto"
    )
    emb3d = tsne.fit_transform(X)

    df = pd.DataFrame(rows)
    df["tsne_x"] = emb3d[:, 0]
    df["tsne_y"] = emb3d[:, 1]
    df["tsne_z"] = emb3d[:, 2]

    fig = px.scatter_3d(
        df,
        x="tsne_x",
        y="tsne_y",
        z="tsne_z",
        color="group",
        hover_name="artist",
        hover_data={
            "title": True,
            "token_idx": True,
            "start_sec": ':.2f',
            "end_sec": ':.2f',
            "tsne_x": False,
            "tsne_y": False,
            "tsne_z": False,
        },
        title="3D t-SNE of 52D music-fragment features"
    )
    fig.update_traces(marker=dict(size=4))
    fig.write_html(out_html_path)
    print(f"Saved feature t-SNE HTML: {out_html_path}")

# =========================================================
# НОВОЕ: ГРАФИКИ ПО БЛОКАМ БЕЗ НОРМАЛИЗАЦИИ
# =========================================================

def plot_feature_block_heatmaps_raw(features_by_group: Dict[str, np.ndarray], out_dir: str):
    ensure_dir(out_dir)
    group_names = list(features_by_group.keys())
    if not group_names:
        return

    for block_name, idxs in FEATURE_GROUPS.items():
        mats = []
        valid_group_names = []
        for g in group_names:
            X = features_by_group[g]
            if X.size == 0:
                continue
            mats.append(np.nanmean(X[:, idxs], axis=0))
            valid_group_names.append(g)

        if not mats:
            continue

        mat = np.vstack(mats)
        feat_labels = [FEATURE_NAMES[i] for i in idxs]

        plt.figure(figsize=(max(6, 0.9 * len(idxs)), max(3, 0.7 * len(valid_group_names))))
        plt.imshow(mat, aspect='auto', cmap='coolwarm')
        plt.yticks(np.arange(len(valid_group_names)), valid_group_names)
        plt.xticks(np.arange(len(feat_labels)), feat_labels, rotation=60, ha='right', fontsize=8)
        plt.colorbar(label='raw mean value')
        plt.title(f'Raw means: {block_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'raw_heatmap_{block_name}.png'), dpi=300)
        plt.close()


def plot_feature_block_barplots_raw(features_by_group: Dict[str, np.ndarray], out_dir: str):
    ensure_dir(out_dir)
    group_names = list(features_by_group.keys())
    if not group_names:
        return

    for block_name, idxs in FEATURE_GROUPS.items():
        valid_groups = []
        values_by_group = []
        for g in group_names:
            X = features_by_group[g]
            if X.size == 0:
                continue
            valid_groups.append(g)
            values_by_group.append(np.nanmean(X[:, idxs], axis=0))

        if not values_by_group:
            continue

        values_by_group = np.array(values_by_group)
        feat_labels = [FEATURE_NAMES[i] for i in idxs]

        n_groups = len(valid_groups)
        n_feats = len(idxs)
        x = np.arange(n_feats)
        width = min(0.8 / max(n_groups, 1), 0.25)

        plt.figure(figsize=(max(8, 1.0 * n_feats), 5))
        for gi, group_name in enumerate(valid_groups):
            plt.bar(
                x + (gi - (n_groups - 1) / 2) * width,
                values_by_group[gi],
                width=width,
                label=group_name
            )

        plt.xticks(x, feat_labels, rotation=60, ha='right')
        plt.ylabel('raw mean value')
        plt.title(f'Raw feature means by group: {block_name}')
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'raw_barplot_{block_name}.png'), dpi=300)
        plt.close()

# =========================================================
# ОСНОВНОЙ PIPELINE
# =========================================================

def main():
    ensure_dir(RESULTS_DIR)
    ensure_dir(DOWNLOAD_AUDIO_DIR)

    print("=" * 100)
    print("1. Загружаем CSV и подготавливаем file_stem")
    csv_df = prepare_csv_with_file_stems(CSV_PATH)
    print(f"CSV rows after cleaning: {len(csv_df)}")

    print("=" * 100)
    print("2. Выбираем случайную подвыборку файлов эмбеддингов")
    selected_embedding_files = choose_random_embedding_files(
        embeddings_dir=EMBEDDINGS_DIR,
        n_random_songs=N_RANDOM_SONGS,
        random_seed=RANDOM_SEED
    )
    print(f"Выбрано файлов: {len(selected_embedding_files)}")
    pd.DataFrame({
        "embedding_file": selected_embedding_files,
        "embedding_file_name": [os.path.basename(x) for x in selected_embedding_files]
    }).to_csv(
        os.path.join(RESULTS_DIR, "selected_random_embedding_files.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 100)
    print("3. Собираем общее облако токенов и метадату из выбранных файлов")
    all_tokens, token_meta_df, selected_tracks_df = build_cloud_and_metadata_from_embedding_files(
        embedding_files=selected_embedding_files,
        csv_df=csv_df,
        token_duration=TOKEN_DURATION
    )
    print(f"Собрано песен: {len(selected_tracks_df)}")
    print(f"Собрано токенов: {all_tokens.shape[0]}")
    print(f"Размерность исходных эмбеддингов: {all_tokens.shape[1]}")

    save_npy(os.path.join(RESULTS_DIR, "all_tokens_128d.npy"), all_tokens)
    token_meta_df.to_csv(
        os.path.join(RESULTS_DIR, "all_tokens_metadata.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    selected_tracks_df.to_csv(
        os.path.join(RESULTS_DIR, "selected_tracks.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 100)
    print("4. PCA -> 30D")
    pca_data, pca_model = apply_pca(all_tokens, pca_dim=PCA_DIM)
    save_npy(os.path.join(RESULTS_DIR, f"all_tokens_pca_{pca_data.shape[1]}d.npy"), pca_data)

    print("=" * 100)
    print("5. Берем столько точек, сколько уместится в память")
    n_total = pca_data.shape[0]
    n_use = n_total
    data_for_tda = pca_data[:n_use].copy()
    meta_for_tda = token_meta_df.iloc[:n_use].reset_index(drop=True).copy()
    print(f"Используем точек для TDA: {n_use} из {n_total}")

    print("=" * 100)
    print("6. Нормализация")
    data_for_tda, norm_suffix = apply_normalization(data_for_tda, normalize_mode=NORMALIZE_MODE)

    print("=" * 100)
    print("7. Удаляем дубликаты")
    unique_data, unique_indices, inverse_indices = make_unique_rows_with_index_map(data_for_tda)
    unique_meta = meta_for_tda.iloc[unique_indices].reset_index(drop=True).copy()
    unique_meta["subset_idx"] = np.arange(len(unique_meta))

    save_npy(os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_unique.npy"), unique_data)
    unique_meta.to_csv(
        os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_unique_metadata.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 100)
    print("8. TDA / ripser")
    holes, dgms, cocycles = get_top_h1_holes(
        unique_data,
        top_k=TOP_K_HOLES,
        n_perm=N_PERM
    )

    dgm_h0 = dgms[0] if len(dgms) > 0 else np.zeros((0, 2))
    dgm_h1 = dgms[1] if len(dgms) > 1 else np.zeros((0, 2))

    save_npy(os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_h0.npy"), dgm_h0)
    save_npy(os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_h1.npy"), dgm_h1)
    save_json(os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_top_holes.json"), holes)

    print("=" * 100)
    print("9. Графики TDA")
    plot_persistence_diagram(
        dgm_h0,
        dgm_h1,
        os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_diagram.png")
    )
    plot_barcode(
        dgm_h1,
        os.path.join(RESULTS_DIR, f"subset_used{norm_suffix}_barcode_h1.png")
    )

    print("=" * 100)
    print("10. Вывод информации по крупнейшим дырам")
    if not holes:
        print("H1-дыры не найдены.")
        return

    print_holes_summary(holes, unique_meta)
    holes_out_dir = os.path.join(RESULTS_DIR, f"top_{TOP_K_HOLES}_holes")
    ensure_dir(holes_out_dir)
    save_hole_metadata(holes, unique_meta, holes_out_dir)

    print("=" * 100)
    print("11. Находим точки, наиболее удаленные от дыр")
    far_indices, far_distances = find_far_from_holes_points(unique_data, holes, n_far=N_FAR_POINTS)
    far_df = unique_meta.iloc[far_indices].copy().reset_index(drop=True)
    far_df["distance_to_nearest_hole_vertex"] = far_distances
    far_df.to_csv(
        os.path.join(RESULTS_DIR, "far_from_holes_points.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 100)
    print("12. Скачиваем только нужные треки и склеиваем аудио")
    hole_point_indices = sorted(set(idx for hole in holes for idx in hole["vertex_indices"]))
    all_needed_indices = sorted(set(hole_point_indices + list(map(int, far_indices.tolist()))))

    if SAVE_AUDIO:
        unique_meta_with_audio = ensure_audio_paths_for_point_indices(
            point_indices=all_needed_indices,
            meta_df=unique_meta,
            download_audio_dir=DOWNLOAD_AUDIO_DIR
        )
        unique_meta_with_audio.to_csv(
            os.path.join(RESULTS_DIR, "subset_unique_metadata_with_audio_paths.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        save_audio_for_holes(
            holes=holes,
            meta_df=unique_meta_with_audio,
            out_dir=holes_out_dir,
            sr=SR,
            add_silence_sec=0.15
        )
    else:
        unique_meta_with_audio = unique_meta.copy()
        unique_meta_with_audio["audio_path"] = None

    print("=" * 100)
    print("13. Считаем 52D характеристики для дыр и далеких точек")
    features_dir = os.path.join(RESULTS_DIR, "features_52d")
    ensure_dir(features_dir)

    features_by_group = {}
    meta_by_group = {}

    for hole in holes:
        group_name = f"hole_{hole['rank']:02d}"
        point_indices = hole["vertex_indices"]
        X_feat, X_meta = compute_features_for_point_indices(point_indices, unique_meta_with_audio)
        features_by_group[group_name] = X_feat
        meta_by_group[group_name] = X_meta
        save_npy(os.path.join(features_dir, f"{group_name}_features.npy"), X_feat)
        X_meta.to_csv(os.path.join(features_dir, f"{group_name}_metadata.csv"), index=False, encoding="utf-8-sig")

    far_group_name = "far_from_holes"
    X_far_feat, X_far_meta = compute_features_for_point_indices(list(map(int, far_indices.tolist())), unique_meta_with_audio)
    features_by_group[far_group_name] = X_far_feat
    meta_by_group[far_group_name] = X_far_meta
    save_npy(os.path.join(features_dir, f"{far_group_name}_features.npy"), X_far_feat)
    X_far_meta.to_csv(os.path.join(features_dir, f"{far_group_name}_metadata.csv"), index=False, encoding="utf-8-sig")

    print("=" * 100)
    print("14. Сохраняем агрегированную статистику 52D признаков")
    save_feature_group_stats(features_by_group, os.path.join(features_dir, "feature_stats_by_group.csv"))
    save_feature_group_block_stats(features_by_group, os.path.join(features_dir, "feature_block_stats_by_group.csv"))

    print("=" * 100)
    print("15. Строим нормализованные 52D-графики")
    features_by_group_norm = build_featurewise_minmax_normalized_groups(features_by_group)

    save_feature_group_stats(
        features_by_group_norm,
        os.path.join(features_dir, "feature_stats_by_group_minmax_normalized.csv")
    )
    save_feature_group_block_stats(
        features_by_group_norm,
        os.path.join(features_dir, "feature_block_stats_by_group_minmax_normalized.csv")
    )

    plot_feature_heatmap(
        features_by_group_norm,
        os.path.join(features_dir, "feature_heatmap_means_minmax_normalized.png"),
        title='Mean 52D features by group (feature-wise min-max normalized)'
    )
    plot_block_radar(
        features_by_group_norm,
        os.path.join(features_dir, "feature_blocks_radar_minmax_normalized.png"),
        title='52D feature blocks comparison (feature-wise min-max normalized)'
    )

    print("=" * 100)
    print("16. Строим графики по блокам без нормализации")
    raw_blocks_dir = os.path.join(features_dir, "raw_feature_block_plots")
    ensure_dir(raw_blocks_dir)

    plot_feature_block_heatmaps_raw(features_by_group, raw_blocks_dir)
    plot_feature_block_barplots_raw(features_by_group, raw_blocks_dir)

    print("=" * 100)
    print("17. t-SNE по исходным 52D признакам")
    plot_feature_tsne_html(
        features_by_group,
        meta_by_group,
        os.path.join(features_dir, "feature_tsne_3d.html")
    )

    print("=" * 100)
    print("ГОТОВО")
    print(f"Результаты сохранены в: {RESULTS_DIR}")


if __name__ == "__main__":
    main()