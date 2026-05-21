import os
import re
import gc
import json
import math
import warnings
import subprocess
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import imageio_ffmpeg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import to_rgba
import scipy
import scipy.signal
import scipy.cluster.hierarchy as sch
from scipy.stats import pearsonr, circmean, ks_2samp, mannwhitneyu
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

from ripser import ripser

# =========================================================
# НАСТРОЙКИ
# =========================================================

BASE_DIR = r"C:\Users\Operator\Desktop\вкр"

CSV_PATH = os.path.join(BASE_DIR, "real_songs.csv")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings_mel")
DOWNLOAD_AUDIO_DIR = os.path.join(BASE_DIR, "songs_for_holes")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
COOKIES_PATH = os.path.join(BASE_DIR, "cookies.txt")

SR = 22050
TOKEN_DURATION = 2.0
BEATS_PER_BAR = 4

PCA_DIM = 30
NORMALIZE_MODE = "axis"

# =========================================================
# ПАРАМЕТРЫ КЛАСТЕРИЗАЦИИ (Этап 1)
# =========================================================
CLUSTER_TARGET_SIZE = 25000
CLUSTER_MAX_SIZE = 35000
N_TOP_CLUSTERS = 10           # Сколько наиболее удалённых кластеров берём для анализа
TOP_K_HOLES_PER_CLUSTER = 5   # Дыр ищем в каждом кластере
BARCODE_TOP_PER_CLUSTER = 50  # Топ дыр на barcode каждого кластера

# =========================================================
# ПАРАМЕТРЫ ЖАНРОВОГО АНАЛИЗА (Этап 2)
# =========================================================
SONGS_PER_GENRE = 300          # Сколько песен на жанр
GENRE_TOP_HOLES = 15           # Сколько дыр анализируем в жанровой статистике
BARCODE_TOP_GENRE = 50

# =========================================================
# ПАРАМЕТРЫ АНАЛИЗА ОТДЕЛЬНЫХ ПЕСЕН (Этап 3)
# =========================================================
SONGS_PER_GENRE_LEVEL3 = 5     # Сколько песен на жанр для поуровневого TDA

# =========================================================
# ОБЩИЕ TDA/FEATURES ПАРАМЕТРЫ
# =========================================================
TOP_K_HOLES = 10
BARCODE_TOP_GLOBAL = 50
HIGH_STD_QUANTILE = 0.80
RADAR_TOP_FEATURES_PER_COMPARISON = 12

SAVE_AUDIO = False             # Не сохраняем аудио — экономим память
YTDLP_TIMEOUT_SEC = 180

FEATURE_TSNE_RANDOM_STATE = 42
FEATURE_TSNE_PERPLEXITY = 30

SONG_SUBSET_SIZE = 10000
USE_ALL_SONGS = False

RIPS_MAXDIM = 1
RIPS_THRESH = None
RIPS_DO_COCYCLES = True

RANDOM_SEED = 42
N_JOBS_FEATURES = max(1, os.cpu_count() // 2)

TOP_K_HOLES_FOR_CLUSTER_DEVIATION = 3

# =========================================================
# ЖАНРОВЫЕ СЛОВАРИ ИСПОЛНИТЕЛЕЙ
# =========================================================
GENRE_ARTISTS = {
    "pop": [
        "Taylor Swift", "Ed Sheeran", "Ariana Grande", "Bruno Mars", "Billie Eilish",
        "Katy Perry", "Justin Bieber", "Rihanna", "Beyonce", "Lady Gaga",
        "Dua Lipa", "Harry Styles", "Olivia Rodrigo", "The Weeknd", "Adele",
        "Sam Smith", "Shawn Mendes", "Charlie Puth", "Camila Cabello", "Selena Gomez",
    ],
    "metal": [
        "Metallica", "Iron Maiden", "Black Sabbath", "Slayer", "Pantera",
        "Megadeth", "Judas Priest", "Ozzy Osbourne", "System of a Down", "Tool",
        "Avenged Sevenfold", "Slipknot", "Rammstein", "Lamb of God", "Mastodon",
        "Dream Theater", "Children of Bodom", "In Flames", "Nightwish", "Opeth",
    ],
    "rock": [
        "The Beatles", "Led Zeppelin", "The Rolling Stones", "Pink Floyd", "Queen",
        "AC/DC", "Nirvana", "Red Hot Chili Peppers", "Foo Fighters", "U2",
        "The Who", "Guns N Roses", "Pearl Jam", "Radiohead", "The Doors",
        "Fleetwood Mac", "Eagles", "David Bowie", "Bruce Springsteen", "Coldplay",
    ],
    "jazz": [
        "Miles Davis", "John Coltrane", "Bill Evans", "Thelonious Monk", "Charlie Parker",
        "Duke Ellington", "Louis Armstrong", "Chet Baker", "Dave Brubeck", "Herbie Hancock",
        "Charles Mingus", "Dizzy Gillespie", "Wayne Shorter", "Sonny Rollins", "Art Blakey",
        "Wynton Marsalis", "Pat Metheny", "Keith Jarrett", "Oscar Peterson", "Ella Fitzgerald",
        # blues — объединены с jazz
        "B.B. King", "Muddy Waters", "Howlin Wolf", "John Lee Hooker", "Buddy Guy",
        "Stevie Ray Vaughan", "Albert King", "Freddie King", "Robert Johnson", "Etta James",
        "Otis Rush", "T-Bone Walker", "Bo Diddley", "Junior Wells", "Koko Taylor",
        "Elmore James", "Son House", "Blind Willie McTell", "Big Mama Thornton", "Willie Dixon",
    ],
    "rap": [
        "Kendrick Lamar", "Jay-Z", "Eminem", "Kanye West", "Drake",
        "Nas", "Tupac Shakur", "The Notorious B.I.G.", "J. Cole", "Lil Wayne",
        "A Tribe Called Quest", "Wu-Tang Clan", "Rakim", "Ice Cube", "Snoop Dogg",
        "Travis Scott", "Future", "21 Savage", "Chance the Rapper", "Tyler the Creator",
    ],
    "edm": [
        "Daft Punk", "The Chemical Brothers", "Underworld", "Kraftwerk", "Aphex Twin",
        "Fatboy Slim", "The Prodigy", "Deadmau5", "Skrillex", "Tiesto",
        "Carl Cox", "Orbital", "Boards of Canada", "Avicii", "Calvin Harris",
        "Martin Garrix", "Armin van Buuren", "David Guetta", "Zedd", "Swedish House Mafia",
    ],
    "country": [
        "Johnny Cash", "Dolly Parton", "Willie Nelson", "George Jones", "Merle Haggard",
        "Hank Williams", "Patsy Cline", "Loretta Lynn", "Kenny Rogers", "Garth Brooks",
        "Alan Jackson", "George Strait", "Shania Twain", "Carrie Underwood", "Tim McGraw",
        "Faith Hill", "Chris Stapleton", "Luke Combs", "Kacey Musgraves", "Zac Brown Band",
    ],
}

HOLE_SEGMENT_COLOR = "#111111"
SONG_TIMELINE_LINEWIDTH = 3.0
SONG_TIMELINE_HOLE_LINEWIDTH = 4.6
SONG_TIMELINE_GAP = 0.18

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

FEATURE_INTERPRETATION = {
    "chroma_0": "Энергия pitch-class 0.",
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
    "dft_mag_0": "Сила первой гармонической компоненты хрома-вектора.",
    "dft_mag_1": "Сила второй гармонической компоненты хрома-вектора.",
    "dft_mag_2": "Сила третьей гармонической компоненты хрома-вектора.",
    "dft_mag_3": "Сила четвертой гармонической компоненты хрома-вектора.",
    "dft_mag_4": "Сила пятой гармонической компоненты хрома-вектора.",
    "dft_phase_0": "Фаза первой гармонической компоненты хрома.",
    "dft_phase_1": "Фаза второй гармонической компоненты хрома.",
    "dft_phase_2": "Фаза третьей гармонической компоненты хрома.",
    "dft_phase_3": "Фаза четвертой гармонической компоненты хрома.",
    "dft_phase_4": "Фаза пятой гармонической компоненты хрома.",
    "tonnetz_0": "Координата Tonnetz.",
    "tonnetz_1": "Координата Tonnetz.",
    "tonnetz_2": "Координата Tonnetz.",
    "tonnetz_3": "Координата Tonnetz.",
    "tonnetz_4": "Координата Tonnetz.",
    "tonnetz_5": "Координата Tonnetz.",
    "tension_dissonance": "Спектральная диссонантность.",
    "tension_hcr": "Harmonic change rate.",
    "tension_ts": "Tonal stability.",
    "mfcc_0": "Низкоуровневая тембровая компонента.",
    "mfcc_1": "MFCC 1.", "mfcc_2": "MFCC 2.", "mfcc_3": "MFCC 3.",
    "mfcc_4": "MFCC 4.", "mfcc_5": "MFCC 5.", "mfcc_6": "MFCC 6.",
    "mfcc_7": "MFCC 7.", "mfcc_8": "MFCC 8.", "mfcc_9": "MFCC 9.",
    "mfcc_10": "MFCC 10.", "mfcc_11": "MFCC 11.", "mfcc_12": "MFCC 12.",
    "spectral_centroid": "Спектральный центр тяжести (яркость).",
    "spectral_bandwidth": "Ширина спектра.",
    "spectral_flatness": "Плоскостность спектра.",
    "dynamics_rms_log": "Средний лог-RMS.",
    "dynamics_dr": "Динамический диапазон.",
    "rhythm_onset_mean": "Средняя сила onset-энвелопы.",
    "rhythm_onset_std": "Дисперсия onset-энвелопы.",
    "rhythm_beat_strength": "Сила периодичности ритма.",
}

# =========================================================
# ЦВЕТОВЫЕ ПАЛИТРЫ
# =========================================================
def _make_gradient_colors(n: int, cmap_name: str = "tab10") -> List:
    cmap = cm.get_cmap(cmap_name)
    return [cmap(i / max(n - 1, 1)) for i in range(n)]

GENRE_COLORS = {
    "pop":     "#E8A838",   # янтарно-оранжевый
    "metal":   "#2B2D42",   # тёмно-синий
    "rock":    "#D62728",   # красный
    "jazz":    "#1A7D5A",   # изумрудный
    "rap":     "#7B2FBE",   # фиолетовый
    "edm":     "#1565C0",   # синий
    "country": "#6B8E23",   # оливковый
}

PLOT_PALETTE = [
    "#1565C0",  # синий
    "#D62728",  # красный
    "#1A7D5A",  # зелёный
    "#7B2FBE",  # фиолетовый
    "#E8A838",  # оранжевый
    "#2B4F6E",  # тёмно-синий
    "#6B3020",  # коричневый
    "#3A7B58",  # зелёный-2
    "#555555",  # серый
    "#6B8E23",  # оливковый
]

BARCODE_COLOR = "#E8952B"  # оранжевый, как в эталонном изображении

def darken_color(color, factor=0.45):
    rgba = np.array(to_rgba(color))
    rgb = rgba[:3] * factor
    return (rgb[0], rgb[1], rgb[2], rgba[3])
# =========================================================
# СЛУЖЕБНЫЕ ФУНКЦИИ
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def sanitize_filename(name: str) -> str:
    name = re.sub(r'[\\/*?:"<>|]', '', str(name))
    name = name.strip().replace(' ', '_')
    return name[:120]

def strip_npy_suffix(filename: str) -> str:
    return filename[:-4] if filename.endswith(".npy") else filename

def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def save_npy(path: str, arr: np.ndarray):
    if not path.endswith(".npy"):
        path += ".npy"
    np.save(path, arr)
    print(f"Saved: {path}, shape={arr.shape}")

def minmax_normalize_axiswise(data: np.ndarray) -> np.ndarray:
    data = data.astype(np.float32)
    mins = np.min(data, axis=0)
    maxs = np.max(data, axis=0)
    ranges = maxs - mins
    safe_ranges = ranges.copy()
    safe_ranges[safe_ranges == 0.0] = 1.0
    norm = (data - mins) / safe_ranges
    norm[:, ranges == 0.0] = 0.0
    return norm.astype(np.float32)

def apply_normalization(data: np.ndarray, normalize_mode: str = "none") -> Tuple[np.ndarray, str]:
    normalize_mode = normalize_mode.lower()
    if normalize_mode == "none":
        return data.astype(np.float32), ""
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
    return unique_data.astype(np.float32), unique_indices, inverse_indices

def build_featurewise_minmax_normalized_groups(
    features_by_group: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    group_names = list(features_by_group.keys())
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
        Xn[:, ranges == 0.0] = 0.0
        norm_groups[g] = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return norm_groups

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

def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)[np.isfinite(np.asarray(x, float))]
    y = np.asarray(y, float)[np.isfinite(np.asarray(y, float))]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

def percentile_of_value_against_sample(value: float, sample: np.ndarray) -> float:
    sample = np.asarray(sample, float)
    sample = sample[np.isfinite(sample)]
    if len(sample) == 0 or not np.isfinite(value):
        return np.nan
    return float(100.0 * np.mean(sample <= value))

def robust_zscore_of_value(value: float, sample: np.ndarray) -> float:
    sample = np.asarray(sample, float)[np.isfinite(np.asarray(sample, float))]
    if len(sample) == 0 or not np.isfinite(value):
        return np.nan
    med = np.median(sample)
    mad = np.median(np.abs(sample - med))
    if mad <= 1e-12:
        sd = np.std(sample)
        return float((value - med) / sd) if sd > 1e-12 else 0.0
    return float((value - med) / (1.4826 * mad))

def infer_feature_group(feature_name: str) -> str:
    for g, idxs in FEATURE_GROUPS.items():
        if feature_name in [FEATURE_NAMES[i] for i in idxs]:
            return g
    return "Unknown"

def get_epoch_label_from_year(year_value):
    if pd.isna(year_value):
        return "unknown"
    try:
        y = int(float(year_value))
    except Exception:
        return "unknown"
    if 1960 <= y < 1980:
        return "60_80"
    if 1980 <= y < 2000:
        return "80_2000"
    if y >= 2000:
        return "2000_plus"
    return "unknown"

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
    if "year" not in df.columns:
        raise ValueError("В CSV отсутствует обязательный столбец 'year'.")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["epoch"] = df["year"].apply(get_epoch_label_from_year)
    df["file_stem"] = df.apply(
        lambda r: f"{sanitize_filename(r['artist'])}_{sanitize_filename(r['title'])}", axis=1
    )
    return df

def list_all_embedding_files(embeddings_dir: str) -> List[str]:
    if not os.path.exists(embeddings_dir):
        raise FileNotFoundError(f"Папка не найдена: {embeddings_dir}")
    files = [
        os.path.join(embeddings_dir, f)
        for f in os.listdir(embeddings_dir)
        if f.lower().endswith(".npy")
    ]
    if not files:
        raise ValueError(f"В папке нет .npy файлов: {embeddings_dir}")
    return sorted(files)

def choose_embedding_files_for_subset(
    embeddings_dir: str,
    subset_size: int,
    use_all_songs: bool,
    random_seed: int = 42
) -> List[str]:
    files = list_all_embedding_files(embeddings_dir)
    if use_all_songs or len(files) <= subset_size:
        print(f"Берём все {len(files)} файлов эмбеддингов.")
        return files
    rng = np.random.RandomState(random_seed)
    idx = rng.choice(len(files), size=subset_size, replace=False)
    chosen = sorted([files[i] for i in idx])
    print(f"Выбрано {len(chosen)} файлов эмбеддингов из {len(files)}.")
    return chosen

def build_cloud_and_metadata_from_embedding_files(
    embedding_files: List[str],
    csv_df: pd.DataFrame,
    token_duration: float = TOKEN_DURATION,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    all_embs, token_rows, selected_tracks = [], [], []
    file_stem_to_rows = {}
    for idx, row in csv_df.iterrows():
        file_stem_to_rows.setdefault(row["file_stem"], []).append((idx, row))

    global_idx = 0
    used_song_counter = 0

    for emb_path in embedding_files:
        fname = os.path.basename(emb_path)
        stem = strip_npy_suffix(fname)
        matched = file_stem_to_rows.get(stem, [])
        if not matched:
            continue
        _, song_row = matched[0]
        try:
            embs = np.load(emb_path, mmap_mode="r")
        except Exception as e:
            print(f"[skip] Ошибка чтения {fname}: {e}")
            continue
        if embs.ndim != 2 or embs.shape[0] == 0:
            continue

        embs = np.asarray(embs, dtype=np.float32)
        used_song_counter += 1
        artist = str(song_row["artist"]).strip()
        title = str(song_row["title"]).strip()
        youtube_id = str(song_row["youtube_id"]).strip()
        year = song_row.get("year", np.nan)
        epoch = song_row.get("epoch", "unknown")

        selected_tracks.append({
            "selected_song_idx": used_song_counter - 1,
            "youtube_id": youtube_id,
            "artist": artist,
            "title": title,
            "year": year,
            "epoch": epoch,
            "file_stem": stem,
            "embedding_file": emb_path,
            "n_tokens": embs.shape[0],
            "embedding_dim": embs.shape[1],
        })
        all_embs.append(embs)

        for token_idx in range(embs.shape[0]):
            token_rows.append({
                "global_idx": global_idx,
                "song_subset_idx": used_song_counter - 1,
                "youtube_id": youtube_id,
                "artist": artist,
                "title": title,
                "year": year,
                "epoch": epoch,
                "file_stem": stem,
                "file_name": f"{stem}.wav",
                "embedding_file": emb_path,
                "token_idx": int(token_idx),
                "start_sec": float(token_idx * token_duration),
                "end_sec": float((token_idx + 1) * token_duration),
            })
            global_idx += 1

    if not all_embs:
        raise ValueError("Не удалось собрать ни одного массива эмбеддингов.")

    return (
        np.vstack(all_embs).astype(np.float32),
        pd.DataFrame(token_rows),
        pd.DataFrame(selected_tracks),
    )

# =========================================================
# PCA
# =========================================================

def apply_pca(data: np.ndarray, pca_dim: int = 30) -> Tuple[np.ndarray, PCA]:
    pca = PCA(n_components=pca_dim, random_state=42)
    pca_data = pca.fit_transform(data)
    explained = float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA: {data.shape[1]}D -> {pca_dim}D, explained variance = {explained:.4f}")
    return pca_data.astype(np.float32), pca

# =========================================================
# КЛАСТЕРИЗАЦИЯ K-MEANS
# =========================================================

def cluster_embeddings_kmeans(
    data: np.ndarray,
    target_cluster_size: int = 20000,
    max_cluster_size: int = 30000,
    random_seed: int = 42,
) -> Tuple[np.ndarray, int, np.ndarray]:
    n_points = data.shape[0]
    n_clusters = max(2, int(np.ceil(n_points / target_cluster_size)))
    print(f"KMeans: {n_points} точек -> {n_clusters} кластеров (target_size={target_cluster_size})")
    km = KMeans(n_clusters=n_clusters, random_state=random_seed, n_init=10)
    labels = km.fit_predict(data)
    centers = km.cluster_centers_.tolist()

    next_label = n_clusters
    changed = True
    while changed:
        changed = False
        for c in range(next_label):
            mask = labels == c
            cnt = int(np.sum(mask))
            if cnt <= max_cluster_size:
                continue
            idx = np.where(mask)[0]
            sub = data[idx]
            sub_km = KMeans(n_clusters=2, random_state=random_seed, n_init=5)
            sub_labels = sub_km.fit_predict(sub)
            new_label = next_label
            next_label += 1
            labels[idx[sub_labels == 1]] = new_label
            centers[c] = sub_km.cluster_centers_[0].tolist()
            centers.append(sub_km.cluster_centers_[1].tolist())
            print(f"  [split] Кластер {c} ({cnt}) -> {int(np.sum(sub_labels==0))} + {int(np.sum(sub_labels==1))}")
            changed = True

    final_n = next_label
    sizes = [int(np.sum(labels == c)) for c in range(final_n)]
    non_empty = [c for c in range(final_n) if sizes[c] > 0]
    if len(non_empty) < final_n:
        remap = {old: new for new, old in enumerate(non_empty)}
        labels = np.array([remap[l] for l in labels], dtype=np.int32)
        centers = [centers[c] for c in non_empty]
        final_n = len(non_empty)

    cluster_centers = np.array(centers, dtype=np.float32)
    sizes = [int(np.sum(labels == c)) for c in range(final_n)]
    print(f"Итого кластеров: {final_n} | min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.0f}")
    return labels.astype(np.int32), final_n, cluster_centers


def select_top_far_clusters(cluster_centers: np.ndarray, n_top: int = 10) -> List[int]:
    """
    Выбирает n_top кластеров, наиболее удалённых друг от друга,
    используя жадный алгоритм максимального покрытия (max-min diversity).
    """
    n = len(cluster_centers)
    if n <= n_top:
        return list(range(n))
    # Начинаем с кластера, наиболее удалённого от центроида всех центроидов
    global_center = np.mean(cluster_centers, axis=0)
    start = int(np.argmax(np.linalg.norm(cluster_centers - global_center, axis=1)))
    selected = [start]
    while len(selected) < n_top:
        # Для каждого кандидата считаем минимальное расстояние до уже выбранных
        min_dists = np.full(n, np.inf)
        for s in selected:
            dists = np.linalg.norm(cluster_centers - cluster_centers[s], axis=1)
            min_dists = np.minimum(min_dists, dists)
        # Исключаем уже выбранных
        for s in selected:
            min_dists[s] = -np.inf
        selected.append(int(np.argmax(min_dists)))
    return selected

# =========================================================
# RIPS (ripser)
# =========================================================

def build_rips_and_get_holes(
    tda_points: np.ndarray,
    tda_point_to_unique_idx: np.ndarray,
    top_k: int = 10,
    maxdim: int = 1,
    thresh: Optional[float] = None,
    do_cocycles: bool = True,
    support_type: str = "ripser_cocycle",
    point_role_name: str = "tda_point",
) -> Tuple[List[Dict], np.ndarray, np.ndarray]:

    print(f"Building Rips PH on {point_role_name}s: n={tda_points.shape[0]}, dim={tda_points.shape[1]}")
    ripser_kwargs = dict(maxdim=maxdim, do_cocycles=do_cocycles)
    if thresh is not None:
        ripser_kwargs["thresh"] = float(thresh)
    res = ripser(tda_points, **ripser_kwargs)
    dgms = res["dgms"]
    cocycles = res.get("cocycles", [])

    dgm_h0 = np.asarray(dgms[0], dtype=np.float64) if len(dgms) > 0 else np.zeros((0, 2), dtype=np.float64)
    dgm_h1_raw = np.asarray(dgms[1], dtype=np.float64) if len(dgms) > 1 else np.zeros((0, 2), dtype=np.float64)

    if len(dgm_h1_raw) == 0:
        print("[warn] H1-классы не найдены.")
        return [], dgm_h0, np.zeros((0, 2), dtype=np.float64)

    finite_mask = np.isfinite(dgm_h1_raw[:, 1])
    finite_indices = np.where(finite_mask)[0]
    dgm_h1 = dgm_h1_raw[finite_mask]
    print(f"H0: {len(dgm_h0)} классов, H1: {len(dgm_h1)} конечных H1-интервалов")

    if len(dgm_h1) == 0:
        return [], dgm_h0, dgm_h1

    h1_cocycles = cocycles[1] if len(cocycles) > 1 else []
    persistence = dgm_h1[:, 1] - dgm_h1[:, 0]
    order_local = np.argsort(persistence)[::-1][:top_k]

    holes = []
    for rank_idx, local_idx in enumerate(order_local, start=1):
        raw_idx = int(finite_indices[local_idx])
        birth = float(dgm_h1_raw[raw_idx, 0])
        death = float(dgm_h1_raw[raw_idx, 1])
        pers = float(death - birth)

        cocycle_edges = []
        cocycle_tda_vertices = []

        if do_cocycles and raw_idx < len(h1_cocycles):
            cyc = np.asarray(h1_cocycles[raw_idx])
            if cyc.ndim == 2 and cyc.shape[1] >= 2:
                verts = set()
                for row in cyc:
                    i = int(row[0])
                    j = int(row[1])
                    val = float(row[2]) if cyc.shape[1] >= 3 else 1.0
                    cocycle_edges.append((i, j, val))
                    verts.add(i)
                    verts.add(j)
                cocycle_tda_vertices = sorted(verts)

        cocycle_unique_indices = sorted(set(
            int(tda_point_to_unique_idx[i])
            for i in cocycle_tda_vertices
            if 0 <= i < len(tda_point_to_unique_idx)
        ))

        holes.append({
            "rank": rank_idx,
            "h1_index_raw": raw_idx,
            "birth": birth,
            "death": death,
            "persistence": pers,
            "support_type": support_type,
            "vertex_indices_tda": cocycle_tda_vertices,
            "vertex_indices": cocycle_unique_indices,
            "cocycle_edges_tda": [
                {"u": int(u), "v": int(v), "value": float(val)}
                for (u, v, val) in cocycle_edges
            ],
        })

    return holes, dgm_h0, dgm_h1

# =========================================================
# BARCODE И PERSISTENCE DIAGRAM
# =========================================================

def plot_barcode(
    dgm_h1: np.ndarray,
    out_path: str,
    max_bars: int = 50,
    title_suffix: str = "",
    cmap_name: str = "plasma",
):
    if len(dgm_h1) == 0:
        print("No H1 classes for barcode.")
        return

    pers = dgm_h1[:, 1] - dgm_h1[:, 0]
    order = np.argsort(pers)[::-1][:max_bars]
    dgm = dgm_h1[order]
    n_bars = len(dgm)

    fig_h = max(3.0, n_bars * 0.095)
    fig, ax = plt.subplots(figsize=(9, fig_h))

    finite_max = np.nanmax(dgm[np.isfinite(dgm[:, 1]), 1]) if np.any(np.isfinite(dgm[:, 1])) else 1.0

    for i, (b, d) in enumerate(dgm):
        x2 = d if np.isfinite(d) else finite_max * 1.05
        ax.hlines(y=i, xmin=b, xmax=x2, colors=BARCODE_COLOR, linewidth=1.2)

    ax.set_ylim(-0.5, n_bars - 0.5)
    ax.margins(y=0)
    ax.set_yticks([])
    ax.set_xlabel("Значение фильтрации", fontsize=10)
    ax.set_ylabel("Индекс интервала", fontsize=10)

    if title_suffix:
        ax.set_title(f"Штрих-код H₁ — {title_suffix}", fontsize=11)
    else:
        ax.set_title("Штрих-код H₁", fontsize=11)

    ax.invert_yaxis()
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close()

def plot_persistence_diagram(dgm_h0: np.ndarray, dgm_h1: np.ndarray, out_path: str,
                              max_h1_points: int = 5000):
    plt.figure(figsize=(6, 6))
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
        plt.scatter(dgm_h0[:, 0], dgm_h0[:, 1], s=8, label="H₀", alpha=0.4, color="#4e79a7")
    if len(dgm_h1):
        y = dgm_h1[:, 1].copy()
        y[~np.isfinite(y)] = mx * 1.05
        plt.scatter(dgm_h1[:, 0], y, s=8, label="H₁", alpha=0.6, color=BARCODE_COLOR)
    lim = mx * 1.1
    plt.plot([0, lim], [0, lim], "--", color="#aaaaaa", linewidth=0.8)
    plt.xlabel("Рождение", fontsize=10)
    plt.ylabel("Смерть", fontsize=10)
    plt.title("Диаграмма персистентности", fontsize=11)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

# =========================================================
# ДЕНДРОГРАММА ДЛЯ СРАВНЕНИЯ ТОПОЛОГИЙ
# =========================================================

def _dgm_to_lifetime_vector(dgm_h: np.ndarray, n_bins: int = 50) -> np.ndarray:
    """
    Преобразует persistence diagram в вектор признаков (гистограмма persistence).
    Используется для построения дендрограммы сравнения топологий.
    """
    if len(dgm_h) == 0:
        return np.zeros(n_bins, dtype=np.float64)
    pers = dgm_h[:, 1] - dgm_h[:, 0]
    pers = pers[np.isfinite(pers)]
    if len(pers) == 0:
        return np.zeros(n_bins, dtype=np.float64)
    hist, _ = np.histogram(pers, bins=n_bins, range=(0, np.nanmax(pers) + 1e-9))
    return hist.astype(np.float64) / (hist.sum() + 1e-12)

def plot_dendrogram(
    label_to_dgm_h0: Dict[str, np.ndarray],
    label_to_dgm_h1: Dict[str, np.ndarray],
    out_dir: str,
    title_prefix: str = "",
    label_colors: Optional[Dict[str, str]] = None,
):
    """
    Строит дендрограммы для H0 и H1.
    label_to_dgm_h0/h1: {label: dgm array (N,2)}
    """
    ensure_dir(out_dir)
    for dim_name, label_to_dgm in [("H0", label_to_dgm_h0), ("H1", label_to_dgm_h1)]:
        labels = list(label_to_dgm.keys())
        if len(labels) < 2:
            print(f"[skip dendrogram {dim_name}] меньше 2 групп.")
            continue
        vecs = np.vstack([_dgm_to_lifetime_vector(label_to_dgm[l]) for l in labels])
        # Евклидово расстояние между векторами персистентности
        from scipy.spatial.distance import pdist, squareform
        dists = pdist(vecs, metric="euclidean")
        linkage = sch.linkage(dists, method="average")

        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 6))
        colors_list = [label_colors.get(l, "#555555") if label_colors else "#555555"
                       for l in labels]
        ddata = sch.dendrogram(
            linkage,
            labels=labels,
            ax=ax,
            orientation="top",
            leaf_rotation=45,
            leaf_font_size=10,
        )
        # Раскрашиваем подписи листьев
        ax.set_xticklabels(
            [lbl.get_text() for lbl in ax.get_xticklabels()],
            rotation=45, ha="right", fontsize=9,
        )
        # if label_colors:
        #     for tick_label in ax.get_xticklabels():
        #         txt = tick_label.get_text()
        #         col = label_colors.get(txt, "#333333")
        #         tick_label.set_color(col)
        dim_label = "H₀" if dim_name == "H0" else "H₁"
        title_str = f"Дендрограмма {dim_label}"
        if title_prefix:
            title_str += f" — {title_prefix}"
        ax.set_title(title_str, fontsize=12)
        ax.set_ylabel("Расстояние", fontsize=10)
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"dendrogram_{dim_name}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved dendrogram: {out_path}")

# =========================================================
# АУДИО — скачиваем фрагмент, считаем фичи, УДАЛЯЕМ файл
# =========================================================

def download_audio_temp(youtube_id: str, tmp_dir: str, ffmpeg_path: str,
                        cookies_path: str) -> Optional[str]:
    """Скачивает аудио во временную папку. Возвращает путь к файлу."""
    ensure_dir(tmp_dir)
    out_path = os.path.join(tmp_dir, f"{youtube_id}.wav")
    if os.path.exists(out_path):
        return out_path
    cmd = [
        "yt-dlp", f"https://www.youtube.com/watch?v={youtube_id}",
        "--ffmpeg-location", ffmpeg_path,
        "-x", "--audio-format", "wav",
        "-o", os.path.join(tmp_dir, f"{youtube_id}.%(ext)s"),
        "--no-playlist",
    ]
    try:
        subprocess.run(cmd, check=True, timeout=YTDLP_TIMEOUT_SEC,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        warnings.warn(f"yt-dlp failed for {youtube_id}: {e}")
        return None
    if os.path.exists(out_path):
        return out_path
    for f in os.listdir(tmp_dir):
        if f.startswith(youtube_id + "."):
            return os.path.join(tmp_dir, f)
    return None

def delete_audio(path: Optional[str]):
    """Удаляет скачанный аудиофайл для экономии памяти."""
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass

# =========================================================
# 52D ПРИЗНАКИ
# =========================================================

def plomp_levelt_roughness(freqs_hz: np.ndarray, amps: np.ndarray) -> float:
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    amps = np.asarray(amps, dtype=float)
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
        y, sr_loaded = librosa.load(
            audio_path, sr=sr, mono=True,
            offset=float(rel_start), duration=float(max(0.0, rel_end - rel_start))
        )
    except Exception:
        return np.zeros(52, dtype=np.float32)
    if len(y) < sr_loaded // 4:
        return np.zeros(52, dtype=np.float32)

    sr = sr_loaded
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    k_idx = np.arange(12)
    T_matrix = np.array([
        np.sin(7 * np.pi * k_idx / 6), np.cos(7 * np.pi * k_idx / 6),
        np.sin(np.pi * k_idx / 2), np.cos(np.pi * k_idx / 2),
        np.sin(2 * np.pi * k_idx / 3), np.cos(2 * np.pi * k_idx / 3),
    ])
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
    spectral_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    spectral_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    spectral_flatness = librosa.feature.spectral_flatness(S=S)[0]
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
        c = np.mean(chroma_cqt[:, mask], axis=1)
        c /= (np.sum(np.abs(c)) + 1e-9)
        dft = np.fft.fft(c)
        f_k = dft[1:6]
        S_bar = np.mean(S[:, mask], axis=1)
        if np.max(S_bar) > 0:
            peaks_idx, _ = scipy.signal.find_peaks(S_bar, height=np.max(S_bar) * 0.05)
        else:
            peaks_idx = np.array([], int)
        dissonance = plomp_levelt_roughness(freqs[peaks_idx], S_bar[peaks_idx])
        t_frames = np.dot(T_matrix, chroma_cqt[:, mask])
        hcr = float(np.sum(np.linalg.norm(t_frames[:, 1:] - t_frames[:, :-1], axis=0)) / (t_frames.shape[1] - 1)) if t_frames.shape[1] > 1 else 0.0
        ts_vals = [pearsonr(c, p)[0] if not np.any(np.isnan(p)) else np.nan for p in ALL_PROFILES]
        ts = float(np.nanmax(ts_vals)) if ts_vals else 0.0
        if np.isnan(ts):
            ts = 0.0
        rms_bar = rms[mask]
        dr = float(np.log1p(np.max(rms_bar)) - np.log1p(np.min(rms_bar))) if len(rms_bar) > 0 else 0.0
        onset_bar = onset_env[mask]
        ac = librosa.autocorrelate(onset_bar, max_size=max(2, len(onset_bar) // 2))
        beat_strength = float(np.max(ac[2:] / (np.sum(ac) + 1e-9))) if len(ac) > 2 else 0.0
        emb = np.concatenate([
            c, np.abs(f_k), np.angle(f_k), np.dot(T_matrix, c),
            [dissonance, hcr, ts],
            np.mean(mfcc[:, mask], axis=1),
            [np.mean(spectral_centroid[mask]), np.mean(spectral_bandwidth[mask]), np.mean(spectral_flatness[mask])],
            [np.mean(rms_log[mask]), dr],
            [np.mean(onset_bar), np.std(onset_bar), beat_strength],
        ])
        if emb.shape[0] == 52:
            embeddings.append(emb)

    if not embeddings:
        return np.zeros(52, dtype=np.float32)
    embeddings = np.array(embeddings)
    track_emb = np.zeros(52, dtype=np.float32)
    phase_start, phase_end = 17, 22
    linear_mask = np.ones(52, dtype=bool)
    linear_mask[phase_start:phase_end] = False
    track_emb[linear_mask] = np.mean(embeddings[:, linear_mask], axis=0)
    track_emb[phase_start:phase_end] = circmean(
        embeddings[:, phase_start:phase_end], axis=0, high=np.pi, low=-np.pi
    )
    return np.nan_to_num(track_emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def _feature_worker(args):
    point_idx, row_dict = args
    audio_path = row_dict.get("audio_path", None)
    try:
        if audio_path and not pd.isna(audio_path) and os.path.exists(str(audio_path)):
            feat = extract_fragment_features(
                str(audio_path),
                float(row_dict["start_sec"]),
                float(row_dict["end_sec"])
            )
        else:
            feat = np.zeros(52, dtype=np.float32)
    except Exception as e:
        warnings.warn(f"Feature extraction failed for point {point_idx}: {e}")
        feat = np.zeros(52, dtype=np.float32)
    row_dict = dict(row_dict)
    row_dict["subset_point_idx"] = int(point_idx)
    return feat, row_dict

def compute_features_for_point_indices_parallel(
    point_indices: List[int], meta_df: pd.DataFrame, n_jobs: int = 4
) -> Tuple[np.ndarray, pd.DataFrame]:
    tasks = [(int(i), meta_df.iloc[int(i)].to_dict()) for i in point_indices if 0 <= int(i) < len(meta_df)]
    if not tasks:
        return np.zeros((0, 52), dtype=np.float32), pd.DataFrame()
    results = []
    if n_jobs <= 1:
        for t in tasks:
            results.append(_feature_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for item in ex.map(_feature_worker, tasks):
                results.append(item)
    feats = [f for f, _ in results]
    rows = [r for _, r in results]
    rows_df = pd.DataFrame(rows).sort_values("subset_point_idx").reset_index(drop=True)
    feat_map = {int(r["subset_point_idx"]): f for r, f in zip(rows, feats)}
    feats_sorted = [feat_map[i] for i in rows_df["subset_point_idx"].tolist()]
    return np.array(feats_sorted, dtype=np.float32), rows_df

# =========================================================
# ФУНКЦИИ СКАЧИВАНИЯ ФРАГМЕНТОВ С УДАЛЕНИЕМ
# =========================================================

def download_features_for_indices_and_delete(
    point_indices: List[int],
    meta_df: pd.DataFrame,
    ffmpeg_path: str,
    cookies_path: str,
    tmp_audio_dir: str,
    n_jobs: int = 4,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Для каждого уникального youtube_id из point_indices:
      1) скачивает аудио во tmp_audio_dir
      2) вычисляет признаки
      3) удаляет аудиофайл
    Возвращает (features [N,52], metadata_df).
    """
    ensure_dir(tmp_audio_dir)
    meta_sub = meta_df.iloc[[i for i in point_indices if 0 <= i < len(meta_df)]].copy().reset_index(drop=True)
    meta_sub["_orig_idx"] = [i for i in point_indices if 0 <= i < len(meta_df)]

    # Группируем по youtube_id
    needed_ids = meta_sub["youtube_id"].unique().tolist()
    yid_to_path: Dict[str, Optional[str]] = {}
    for yid in needed_ids:
        path = download_audio_temp(yid, tmp_audio_dir, ffmpeg_path, cookies_path)
        yid_to_path[yid] = path

    meta_sub["audio_path"] = meta_sub["youtube_id"].map(yid_to_path)

    # Извлекаем признаки
    tasks = []
    for _, row in meta_sub.iterrows():
        tasks.append((int(row["_orig_idx"]), row.to_dict()))

    results = []
    if n_jobs <= 1:
        for t in tasks:
            results.append(_feature_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for item in ex.map(_feature_worker, tasks):
                results.append(item)

    # Удаляем аудио
    for path in yid_to_path.values():
        delete_audio(path)

    feats = [f for f, _ in results]
    rows = [r for _, r in results]
    rows_df = pd.DataFrame(rows)
    if rows_df.empty:
        return np.zeros((0, 52), dtype=np.float32), rows_df
    rows_df = rows_df.sort_values("subset_point_idx").reset_index(drop=True)
    feat_map = {int(r["subset_point_idx"]): f for r, f in zip(rows, feats)}
    feats_sorted = [feat_map[i] for i in rows_df["subset_point_idx"].tolist()]
    return np.array(feats_sorted, dtype=np.float32), rows_df

# =========================================================
# STD ГРАФИКИ ПО ГРУППАМ ФИЧЕЙ ДЛЯ НЕСКОЛЬКИХ КЛАСТЕРОВ
# =========================================================

def plot_cluster_feature_std_by_group(
    cluster_ids: List[int],
    cluster_features: Dict[int, np.ndarray],
    out_dir: str,
    cmap_name: str = "tab10",
):
    """
    Для каждой группы признаков — один график с std по кластерам.
    cluster_features: {cluster_id: ndarray (N, 52)}
    """
    ensure_dir(out_dir)
    cmap = cm.get_cmap(cmap_name)
    colors = [cmap(i / max(len(cluster_ids) - 1, 1)) for i in range(len(cluster_ids))]
    for block_name, idxs in FEATURE_GROUPS.items():
        feat_labels = [FEATURE_NAMES[i] for i in idxs]
        n_feats = len(feat_labels)
        x = np.arange(n_feats)
        width = min(0.8 / max(len(cluster_ids), 1), 0.18)
        fig, ax = plt.subplots(figsize=(max(8, n_feats), 5))
        for ki, cid in enumerate(cluster_ids):
            X = cluster_features.get(cid, np.zeros((0, 52), dtype=np.float32))
            if X.size == 0:
                continue
            stds = np.nanstd(X[:, idxs], axis=0)
            ax.bar(x + (ki - (len(cluster_ids) - 1) / 2) * width, stds,
                   width=width, label=f"Кластер {cid}", color=colors[ki], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(feat_labels, rotation=55, ha="right", fontsize=8)
        ax.set_ylabel("Стандартное отклонение", fontsize=9)
        ax.set_title(f"Вариативность признаков [{block_name}]", fontsize=11)
        ax.legend(fontsize=7, ncol=2, frameon=False)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"std_{block_name}.png"), dpi=300)
        plt.close()



def plot_genre_feature_std_by_group(
    genres: List[str],
    genre_features: Dict[str, np.ndarray],
    out_dir: str,
    genre_colors: Optional[Dict[str, str]] = None,
):
    """
    Для каждой группы признаков — один STD-график по жанрам.
    genre_features: {genre: ndarray (N, 52)}
    """
    ensure_dir(out_dir)
    for block_name, idxs in FEATURE_GROUPS.items():
        feat_labels = [FEATURE_NAMES[i] for i in idxs]
        n_feats = len(feat_labels)
        x = np.arange(n_feats)
        width = min(0.8 / max(len(genres), 1), 0.18)
        fig, ax = plt.subplots(figsize=(max(8, n_feats), 5))
        for ki, genre in enumerate(genres):
            X = genre_features.get(genre, np.zeros((0, 52), dtype=np.float32))
            if X.size == 0:
                continue
            stds = np.nanstd(X[:, idxs], axis=0)
            color = genre_colors.get(genre, PLOT_PALETTE[ki % len(PLOT_PALETTE)]) if genre_colors else PLOT_PALETTE[ki % len(PLOT_PALETTE)]
            ax.bar(x + (ki - (len(genres) - 1) / 2) * width, stds,
                   width=width, label=genre, color=color, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(feat_labels, rotation=55, ha="right", fontsize=8)
        ax.set_ylabel("Стандартное отклонение", fontsize=9)
        ax.set_title(f"Вариативность признаков [{block_name}] по жанрам", fontsize=11)
        ax.legend(fontsize=8, ncol=2, frameon=False)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"std_genre_{block_name}.png"), dpi=300)
        plt.close()

# =========================================================
# РАДАР ПО ГРУППАМ ФИЧЕЙ (усреднённые значения)
# =========================================================

def plot_radar_by_feature_group(
    group_features: Dict[str, np.ndarray],
    out_path: str,
    title: str = "Radar",
    group_colors: Optional[Dict[str, str]] = None,
    cmap_name: str = "plasma",
):
    """
    Один радар: по окружности — признаки одной группы.
    group_features: {group_label: ndarray (N, 52)}
    """
    block_names = list(FEATURE_GROUPS.keys())
    n = len(block_names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    groups = list(group_features.keys())
    if group_colors is None:
        colors_list = _make_gradient_colors(len(groups), cmap_name)
        group_colors = {g: colors_list[i] for i, g in enumerate(groups)}

    for g in groups:
        X = group_features[g]
        if X.size == 0:
            continue
        vals = [float(np.nanmean(np.abs(X[:, idxs]))) for _, idxs in FEATURE_GROUPS.items()]
        vals += vals[:1]
        color = group_colors.get(g, "#888888")
        ax.plot(angles, vals, linewidth=2, label=g, color=color)
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(block_names, fontsize=9)
    ax.set_title(title, pad=25, fontsize=11)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def plot_radar_per_feature_group(
    group_features: Dict[str, np.ndarray],
    out_dir: str,
    title_prefix: str = "Radar",
    group_colors: Optional[Dict[str, str]] = None,
    cmap_name: str = "plasma",
):
    """
    По одному радару на каждую группу признаков.
    """
    ensure_dir(out_dir)
    groups = list(group_features.keys())
    if group_colors is None:
        colors_list = _make_gradient_colors(len(groups), cmap_name)
        group_colors = {g: colors_list[i] for i, g in enumerate(groups)}

    for block_name, idxs in FEATURE_GROUPS.items():
        feat_labels = [FEATURE_NAMES[i] for i in idxs]
        n_feats = len(feat_labels)
        if n_feats < 2:
            continue
        angles = np.linspace(0, 2 * np.pi, n_feats, endpoint=False).tolist()
        angles += angles[:1]
        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
        for g in groups:
            X = group_features[g]
            if X.size == 0:
                continue
            vals = np.nanmean(X[:, idxs], axis=0).astype(float).tolist()
            vals += vals[:1]
            color = group_colors.get(g, "#888888")
            ax.plot(angles, vals, linewidth=2, label=g, color=color)
            ax.fill(angles, vals, alpha=0.07, color=color)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feat_labels, fontsize=9)
        ax.set_title(f"{title_prefix}: {block_name}", pad=25, fontsize=11)
        ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8, frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"radar_{block_name}.png"), dpi=300)
        plt.close()

# =========================================================
# РАДАР ПРОЦЕНТНЫХ ОТКЛОНЕНИЙ ДЫР ОТ ТИПИЧНЫХ ТОЧЕК
# =========================================================

def compute_hole_pct_deviation(
    hole_features: np.ndarray,
    typical_features: np.ndarray,
) -> np.ndarray:
    """
    Возвращает вектор длины 52: процентное отклонение среднего дыры
    от среднего типичных точек, по каждому признаку.
    """
    if hole_features.size == 0 or typical_features.size == 0:
        return np.zeros(52, dtype=np.float64)
    hole_mean = np.nanmean(hole_features, axis=0)
    typ_mean = np.nanmean(typical_features, axis=0)
    denom = np.where(np.abs(typ_mean) > 1e-9, np.abs(typ_mean), 1.0)
    return 100.0 * (hole_mean - typ_mean) / denom

def plot_hole_deviation_radars(
    holes_deviations: Dict[str, np.ndarray],
    typical_features: np.ndarray,
    out_dir: str,
    cmap_name: str = "plasma",
    title_prefix: str = "Hole deviation",
):
    """
    Для каждой группы признаков — один радар с процентным отклонением дыр.
    holes_deviations: {hole_label: ndarray (52,)} — вектор отклонений по всем фичам
    """
    ensure_dir(out_dir)
    labels = list(holes_deviations.keys())
    colors = _make_gradient_colors(len(labels), cmap_name)
    color_map = {l: colors[i] for i, l in enumerate(labels)}

    for block_name, idxs in FEATURE_GROUPS.items():
        feat_labels = [FEATURE_NAMES[i] for i in idxs]
        n_feats = len(feat_labels)
        if n_feats < 2:
            continue
        angles = np.linspace(0, 2 * np.pi, n_feats, endpoint=False).tolist()
        angles += angles[:1]
        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
        for lbl in labels:
            dev = holes_deviations[lbl]
            vals = dev[idxs].tolist()
            vals += vals[:1]
            ax.plot(angles, vals, linewidth=2, label=lbl, color=color_map[lbl])
            ax.fill(angles, vals, alpha=0.06, color=color_map[lbl])
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feat_labels, fontsize=9)
        ax.set_title(f"{title_prefix}: {block_name}", pad=25, fontsize=11)
        ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8, frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"hole_dev_radar_{block_name}.png"), dpi=300)
        plt.close()

def compute_hole_normalized_deviation(
    hole_features: np.ndarray,
    typical_features: np.ndarray,
) -> np.ndarray:
    """
    Нормализованная метрика отклонения в диапазоне [0, 1].
    Для каждого признака:
      1) считаем среднее значение на дыре
      2) считаем robust z-score относительно типичных точек
      3) переводим в [0,1] через 1 - exp(-abs(z))
    """
    if hole_features.size == 0 or typical_features.size == 0:
        return np.zeros(52, dtype=np.float64)

    hole_mean = np.nanmean(hole_features, axis=0)
    out = np.zeros(52, dtype=np.float64)

    for j in range(52):
        sample = typical_features[:, j]
        z = robust_zscore_of_value(hole_mean[j], sample)
        if not np.isfinite(z):
            z = 0.0
        out[j] = 1.0 - np.exp(-abs(z))

    return np.clip(out, 0.0, 1.0)

def plot_group_deviation_radars_normalized(
    label_to_dev: Dict[str, np.ndarray],
    out_dir: str,
    colors_map: Optional[Dict[str, str]] = None,
    title_prefix: str = "Deviation",
):
    ensure_dir(out_dir)
    labels = list(label_to_dev.keys())
    if colors_map is None:
        colors = _make_gradient_colors(len(labels))
        colors_map = {lbl: colors[i] for i, lbl in enumerate(labels)}

    block_names = list(FEATURE_GROUPS.keys())
    n_blocks = len(block_names)
    angles = np.linspace(0, 2 * np.pi, n_blocks, endpoint=False).tolist()
    angles += angles[:1]

    for mode, suffix in [("mean", "mean"), ("max", "max")]:
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        for lbl in labels:
            dev = label_to_dev[lbl]
            vals = []
            for block_name, idxs in FEATURE_GROUPS.items():
                block = dev[idxs]
                if mode == "mean":
                    vals.append(float(np.nanmean(block)))
                else:
                    vals.append(float(np.nanmax(block)))
            vals += vals[:1]

            color = colors_map.get(lbl, "#555555")
            ax.plot(angles, vals, linewidth=2, label=lbl, color=color)
            ax.fill(angles, vals, alpha=0.06, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(block_names, fontsize=10)
        ax.set_ylim(0.0, 1.0)
        mode_ru = "среднее" if mode == "mean" else "максимум"
        ax.set_title(f"{title_prefix} — {mode_ru} нормализованное отклонение",
                     pad=30, fontsize=11)
        ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.1), fontsize=9, frameon=False)
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{sanitize_filename(title_prefix)}_{suffix}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
# =========================================================
# ЖАНРОВЫЕ ФУНКЦИИ
# =========================================================

def assign_genre_to_tracks(csv_df: pd.DataFrame, genre_artists: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Добавляет столбец 'genre' к csv_df на основе artist.
    Один исполнитель может попасть только в первый подходящий жанр.
    """
    artist_to_genre = {}
    for genre, artists in genre_artists.items():
        for a in artists:
            a_norm = a.strip().lower()
            if a_norm not in artist_to_genre:
                artist_to_genre[a_norm] = genre

    def _map(artist):
        return artist_to_genre.get(str(artist).strip().lower(), None)

    df = csv_df.copy()
    df["genre"] = df["artist"].apply(_map)
    return df

def sample_songs_per_genre(
    genre_tracks_df: pd.DataFrame,
    n_per_genre: int,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Из датафрейма с колонкой 'genre' выбирает до n_per_genre песен на жанр
    (по уникальным file_stem, чтобы не дублировать).
    """
    rows = []
    rng = np.random.RandomState(random_seed)
    for genre in sorted(genre_tracks_df["genre"].dropna().unique()):
        sub = genre_tracks_df[genre_tracks_df["genre"] == genre].drop_duplicates(subset="file_stem")
        if len(sub) > n_per_genre:
            sub = sub.sample(n=n_per_genre, random_state=random_seed)
        rows.append(sub)
        print(f"  Жанр [{genre}]: {len(sub)} песен")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

# =========================================================
# ЖАНРОВАЯ СТАТИСТИКА ПО ДЫРАМ
# =========================================================

def compute_genre_hole_stats(
    holes: List[Dict],
    meta_df: pd.DataFrame,
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Для каждой дыры из top_n:
    - число уникальных песен и артистов
    - есть ли дыра, образованная одним артистом / одной песней
    """
    rows = []
    for hole in holes[:top_n]:
        idxs = hole.get("vertex_indices", [])
        songs = set()
        artists = set()
        for idx in idxs:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx]
                songs.add(str(row.get("file_stem", idx)))
                artists.add(str(row.get("artist", "")))
        rows.append({
            "hole_rank": hole["rank"],
            "persistence": hole["persistence"],
            "birth": hole["birth"],
            "death": hole["death"],
            "n_vertices": len(idxs),
            "n_unique_songs": len(songs),
            "n_unique_artists": len(artists),
            "single_artist": len(artists) == 1,
            "single_song": len(songs) == 1,
            "artists": "; ".join(sorted(artists)[:10]),
        })
    return pd.DataFrame(rows)

# =========================================================
# ДВОЙНОЙ РАДАР ДЛЯ ЖАНРОВ (среднее и максимальное отклонение по группе)
# =========================================================

def plot_genre_group_deviation_radars(
    genre_hole_deviations: Dict[str, np.ndarray],
    out_dir: str,
    genre_colors: Optional[Dict[str, str]] = None,
):
    """
    2 радара:
    - Радар 1: среднее процентное отклонение дыры по группе фичей
    - Радар 2: максимальное процентное отклонение дыры по группе фичей
    По окружности — группы фичей. Линии — жанры.
    genre_hole_deviations: {genre: ndarray(52,)} — вектор % отклонений
    """
    ensure_dir(out_dir)
    genres = list(genre_hole_deviations.keys())
    if genre_colors is None:
        colors_list = _make_gradient_colors(len(genres), "tab10")
        genre_colors = {g: colors_list[i] for i, g in enumerate(genres)}

    block_names = list(FEATURE_GROUPS.keys())
    n_blocks = len(block_names)
    angles = np.linspace(0, 2 * np.pi, n_blocks, endpoint=False).tolist()
    angles += angles[:1]

    for mode, label in [("mean", "Среднее % отклонение"), ("max", "Максимальное % отклонение")]:
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        for g in genres:
            dev = genre_hole_deviations[g]
            vals = []
            for block_name, idxs in FEATURE_GROUPS.items():
                block_dev = np.abs(dev[idxs])
                if mode == "mean":
                    vals.append(float(np.nanmean(block_dev)))
                else:
                    vals.append(float(np.nanmax(block_dev)))
            vals += vals[:1]
            color = genre_colors.get(g, "#888888")
            ax.plot(angles, vals, linewidth=2, label=g, color=color)
            ax.fill(angles, vals, alpha=0.07, color=color)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(block_names, fontsize=10)
        ax.set_title(f"Жанры — {label} по группам признаков",
                     pad=30, fontsize=11)
        ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.1), fontsize=9, frameon=False)
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"genre_group_deviation_{mode}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved genre deviation radar ({mode}): {out_path}")

# =========================================================
# t-SNE ВИЗУАЛИЗАЦИИ
# =========================================================

def plot_tsne_clusters(
    data: np.ndarray,
    labels: np.ndarray,
    selected_cluster_ids: List[int],
    out_path: str,
    n_show: int = 5000,
    random_seed: int = 42,
    title: str = "t-SNE: 10 кластеров",
):
    rng = np.random.RandomState(random_seed)
    # Берём только точки из выбранных кластеров + случайную выборку фона
    mask_selected = np.isin(labels, selected_cluster_ids)
    idx_selected = np.where(mask_selected)[0]
    idx_other = np.where(~mask_selected)[0]

    n_other = min(n_show - len(idx_selected), len(idx_other))
    if n_other > 0:
        idx_other_sample = rng.choice(idx_other, size=n_other, replace=False)
    else:
        idx_other_sample = np.array([], dtype=int)

    all_idx = np.concatenate([idx_selected, idx_other_sample])
    X_show = data[all_idx]
    lbls_show = labels[all_idx]

    X_pca = PCA(n_components=min(10, X_show.shape[1]), random_state=random_seed).fit_transform(X_show)
    perp = min(30, max(5, len(X_pca) - 1))
    emb = TSNE(n_components=2, perplexity=perp, random_state=random_seed,
               init="random", learning_rate="auto").fit_transform(X_pca)

    sel_set = set(selected_cluster_ids)
    colors_map = {}
    palette = _make_gradient_colors(len(selected_cluster_ids), "tab10")
    for i, cid in enumerate(selected_cluster_ids):
        colors_map[cid] = palette[i]

    fig, ax = plt.subplots(figsize=(11, 9))
    # Фон
    bg_mask = np.array([l not in sel_set for l in lbls_show])
    if np.any(bg_mask):
        ax.scatter(emb[bg_mask, 0], emb[bg_mask, 1], s=4, c="#cccccc", alpha=0.3, label="other")
    # Выбранные кластеры
    for cid in selected_cluster_ids:
        m = lbls_show == cid
        if np.any(m):
            ax.scatter(emb[m, 0], emb[m, 1], s=14, c=[colors_map[cid]], alpha=0.7,
                       label=f"Cluster {cid}")
    ax.legend(fontsize=8, markerscale=2, ncol=2, loc="best", frameon=False)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved t-SNE: {out_path}")

def plot_tsne_genres(
    embedding_files_by_genre: Dict[str, List[str]],
    out_path: str,
    pca_obj: PCA,
    genre_colors: Optional[Dict[str, str]] = None,
    random_seed: int = 42,
    n_per_genre: int = 500,
):
    """
    t-SNE по эмбеддингам из файлов по жанрам.
    """
    all_vecs, all_genres = [], []
    rng = np.random.RandomState(random_seed)
    for genre, files in embedding_files_by_genre.items():
        vecs = []
        for f in files:
            try:
                e = np.load(f, mmap_mode="r").astype(np.float32)
                if e.ndim == 2 and e.shape[0] > 0:
                    vecs.append(e)
            except Exception:
                pass
        if not vecs:
            continue
        vecs = np.vstack(vecs)
        if len(vecs) > n_per_genre:
            idx = rng.choice(len(vecs), size=n_per_genre, replace=False)
            vecs = vecs[idx]
        all_vecs.append(vecs)
        all_genres.extend([genre] * len(vecs))

    if not all_vecs:
        return
    X = np.vstack(all_vecs)
    X_pca = pca_obj.transform(X)
    perp = min(30, max(5, len(X_pca) - 1))
    emb = TSNE(n_components=2, perplexity=perp, random_state=random_seed,
               init="random", learning_rate="auto").fit_transform(X_pca)

    genres_unique = list(dict.fromkeys(all_genres))
    if genre_colors is None:
        pal = _make_gradient_colors(len(genres_unique), "tab10")
        genre_colors = {g: pal[i] for i, g in enumerate(genres_unique)}

    fig, ax = plt.subplots(figsize=(10, 8))
    for g in genres_unique:
        m = np.array([x == g for x in all_genres])
        ax.scatter(emb[m, 0], emb[m, 1], s=8, c=[genre_colors[g]], alpha=0.65, label=g)
    ax.legend(fontsize=9, markerscale=2, frameon=False)
    ax.set_title("t-SNE: жанры", fontsize=12)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved genre t-SNE: {out_path}")

def plot_tsne_songs(
    song_embeddings: Dict[str, Tuple[np.ndarray, str]],
    out_path: str,
    pca_obj: PCA,
    genre_colors: Optional[Dict[str, str]] = None,
    random_seed: int = 42,
):
    """
    t-SNE для отдельных песен. Каждая точка = один токен.
    song_embeddings: {song_label: (ndarray [N,D], genre_str)}
    """
    all_vecs, all_labels, all_genres = [], [], []
    for label, (vecs, genre) in song_embeddings.items():
        all_vecs.append(vecs)
        all_labels.extend([label] * len(vecs))
        all_genres.extend([genre] * len(vecs))

    if not all_vecs:
        return
    X = np.vstack(all_vecs)
    X_pca = pca_obj.transform(X.astype(np.float32))
    perp = min(30, max(5, len(X_pca) - 1))
    emb = TSNE(n_components=2, perplexity=perp, random_state=random_seed,
               init="random", learning_rate="auto").fit_transform(X_pca)

    genres_unique = list(dict.fromkeys(all_genres))
    if genre_colors is None:
        pal = _make_gradient_colors(len(genres_unique), "tab10")
        genre_colors = {g: pal[i] for i, g in enumerate(genres_unique)}

    fig, ax = plt.subplots(figsize=(13, 10))
    for label in dict.fromkeys(all_labels):
        m = np.array([x == label for x in all_labels])
        genre = all_genres[[i for i, x in enumerate(all_labels) if x == label][0]]
        ax.scatter(emb[m, 0], emb[m, 1], s=18, c=[genre_colors.get(genre, "#888888")], alpha=0.6)
        # Подпись в центре облака точек
        cx, cy = np.mean(emb[m, 0]), np.mean(emb[m, 1])
        ax.annotate(f"{label}\n({genre})", (cx, cy), fontsize=7, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, ec="none"))

    # Легенда по жанрам
    for g in genres_unique:
        ax.scatter([], [], s=40, c=[genre_colors.get(g, "#888888")], label=g)
    ax.legend(fontsize=9, markerscale=1.5, frameon=False)
    ax.set_title("t-SNE: отдельные композиции", fontsize=12)
    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved songs t-SNE: {out_path}")

# =========================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ ПОИСКА ДЫР
# =========================================================

def collect_hole_indices(holes: List[Dict]) -> List[int]:
    return sorted(set(idx for hole in holes for idx in hole["vertex_indices"]))

def find_typical_non_hole_central(data: np.ndarray, holes: List[Dict], n_points: int = 300):
    hole_set = set(collect_hole_indices(holes))
    non_hole_idx = np.array([i for i in range(data.shape[0]) if i not in hole_set], dtype=int)
    if len(non_hole_idx) == 0:
        return np.array([], int)
    nh_data = data[non_hole_idx]
    dists = np.linalg.norm(nh_data - np.mean(nh_data, axis=0, keepdims=True), axis=1)
    return non_hole_idx[np.argsort(dists)[:min(n_points, len(non_hole_idx))]].astype(int)

def print_holes_summary(holes: List[Dict], meta_df: pd.DataFrame):
    for hole in holes:
        print("-" * 80)
        print(f"Hole rank={hole['rank']} | birth={hole['birth']:.6f} | "
              f"death={hole['death']:.6f} | persistence={hole['persistence']:.6f}")
        print(f"Support vertices: {hole['vertex_indices']}")
        for idx in hole["vertex_indices"]:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx]
                print(f"  idx={idx} | artist={row['artist']} | title={row['title']} | "
                      f"[{row['start_sec']:.2f}, {row['end_sec']:.2f}] sec")

def save_hole_metadata(holes: List[Dict], meta_df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)
    all_rows = []
    for hole in holes:
        for idx in hole["vertex_indices"]:
            if 0 <= idx < len(meta_df):
                row = meta_df.iloc[idx].to_dict()
                row.update({
                    "subset_point_idx": int(idx),
                    "hole_rank": hole["rank"],
                    "hole_birth": hole["birth"],
                    "hole_death": hole["death"],
                    "hole_persistence": hole["persistence"],
                })
                all_rows.append(row)
    pd.DataFrame(all_rows).to_csv(
        os.path.join(out_dir, "all_holes_points.csv"),
        index=False, encoding="utf-8-sig"
    )

# =========================================================
# ОСНОВНОЙ PIPELINE
# =========================================================

def analyze_song_hole_positions(
    holes: List[Dict],
    n_tokens_total: int,
    out_csv_path: str,
):
    """
    Для каждой дыры сохраняет нормализованные позиции токенов, которые её образуют.
    position_norm = token_idx / max(n_tokens_total - 1, 1)
    """
    rows = []
    if n_tokens_total <= 0:
        pd.DataFrame(rows).to_csv(out_csv_path, index=False, encoding="utf-8-sig")
        return

    for hole in holes:
        idxs = hole.get("vertex_indices", [])
        if not idxs:
            continue

        pos_norm = [float(idx / max(n_tokens_total - 1, 1)) for idx in idxs]
        rows.append({
            "hole_rank": hole.get("rank"),
            "birth": hole.get("birth"),
            "death": hole.get("death"),
            "persistence": hole.get("persistence"),
            "n_vertices": len(idxs),
            "position_mean_norm": float(np.mean(pos_norm)),
            "position_std_norm": float(np.std(pos_norm)),
            "position_min_norm": float(np.min(pos_norm)),
            "position_max_norm": float(np.max(pos_norm)),
            "positions_norm": ";".join([f"{p:.4f}" for p in pos_norm]),
        })

    pd.DataFrame(rows).to_csv(out_csv_path, index=False, encoding="utf-8-sig")
    
def build_song_hole_intervals(
    holes: List[Dict],
    n_tokens_total: int,
    only_largest_hole: bool = True,
) -> List[Tuple[float, float]]:
    """
    Возвращает интервалы по индексам вершин дыр, нормированные в [0,1].
    По умолчанию берётся только самая долгоживущая дыра, чтобы на таймлайне
    тёмным цветом были выделены только её фрагменты.
    """
    if n_tokens_total <= 1 or not holes:
        return []
    denom = max(n_tokens_total - 1, 1)

    holes_to_use = holes[:1] if only_largest_hole else holes
    intervals = []
    for hole in holes_to_use:
        idxs = hole.get("vertex_indices", [])
        if not idxs:
            continue
        idxs = sorted(set(int(i) for i in idxs if 0 <= int(i) < n_tokens_total))
        if not idxs:
            continue
        x0 = idxs[0] / denom
        x1 = idxs[-1] / denom
        intervals.append((float(x0), float(x1)))

    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for cur_start, cur_end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if cur_start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, cur_end))
        else:
            merged.append((cur_start, cur_end))
    return merged

def plot_song_hole_timelines(
    song_rows: List[Dict],
    out_path: str,
    genre_colors: Dict[str, str],
    hole_color: str = HOLE_SEGMENT_COLOR,
    line_width: float = SONG_TIMELINE_LINEWIDTH,
    hole_line_width: float = SONG_TIMELINE_HOLE_LINEWIDTH,
    gap: float = SONG_TIMELINE_GAP,
):
    """
    Общий график:
      - каждая песня = горизонтальная линия от 0 до 1
      - цвет линии = цвет жанра
      - участки, принадлежащие дырам = поверх закрашиваются hole_color
    song_rows: список словарей с ключами:
      label, genre, intervals
    """
    if not song_rows:
        print("No song rows for hole timelines.")
        return

    n = len(song_rows)
    fig_h = max(4.5, n * 0.28)
    fig, ax = plt.subplots(figsize=(14, fig_h))

    y_positions = np.arange(n, dtype=float) * gap

    for i, row in enumerate(song_rows):
        label = row["label"]
        genre = row["genre"]
        intervals = row.get("intervals", [])

        y = y_positions[i]
        base_color = genre_colors.get(genre, "#777777")

        ax.hlines(y=y, xmin=0.0, xmax=1.0, colors=base_color,
                  linewidth=line_width, alpha=0.95)

        hole_seg_color = darken_color(base_color, factor=0.35)
        for x0, x1 in intervals:
            ax.hlines(y=y, xmin=x0, xmax=x1, colors=hole_seg_color,
                    linewidth=hole_line_width, alpha=1.0)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-gap, y_positions[-1] + gap if len(y_positions) else 1.0)
    ax.set_xlabel("Нормированная длина песни", fontsize=11)
    ax.set_title("Фрагменты песен, образующие дыры", fontsize=13)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row["label"] for row in song_rows], fontsize=8)
    ax.invert_yaxis()

    for tick in ax.get_yticklabels():
        tick.set_color("black")

    ax.grid(axis="x", linestyle="--", alpha=0.25)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    legend_handles = []
    used_genres = []
    for row in song_rows:
        g = row["genre"]
        if g not in used_genres:
            used_genres.append(g)

    for g in used_genres:
        legend_handles.append(
            plt.Line2D([0], [0], color=genre_colors.get(g, "#777777"),
                       lw=line_width, label=g)
        )
    legend_handles.append(
        plt.Line2D([0], [0], color=hole_color, lw=hole_line_width,
                   label="фрагменты дыр")
    )

    ax.legend(handles=legend_handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.05), ncol=min(5, len(legend_handles)),
              frameon=False, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    
def save_song_hole_intervals_table(
    song_rows: List[Dict],
    out_csv_path: str,
):
    rows = []
    for row in song_rows:
        label = row["label"]
        genre = row["genre"]
        file_stem = row.get("file_stem", "")
        intervals = row.get("intervals", [])

        if not intervals:
            rows.append({
                "label": label,
                "genre": genre,
                "file_stem": file_stem,
                "interval_start_norm": np.nan,
                "interval_end_norm": np.nan,
                "interval_width_norm": np.nan,
            })
            continue

        for x0, x1 in intervals:
            rows.append({
                "label": label,
                "genre": genre,
                "file_stem": file_stem,
                "interval_start_norm": float(x0),
                "interval_end_norm": float(x1),
                "interval_width_norm": float(x1 - x0),
            })

    pd.DataFrame(rows).to_csv(out_csv_path, index=False, encoding="utf-8-sig")


def plot_combined_cluster_barcode(
    cluster_dgm_h1: Dict[int, np.ndarray],
    out_path: str,
    top_per_cluster: int = 3,
    max_total_bars: int = 100,
):
    """
    Объединённый штрих-код H₁: берём top_per_cluster самых персистентных дыр
    из каждого кластера и рисуем единый барcode без разбивки по цветам.
    Это визуализация общего пространства через наиболее устойчивые дыры.
    """
    all_intervals = []
    for cid, dgm in cluster_dgm_h1.items():
        if len(dgm) == 0:
            continue
        pers = dgm[:, 1] - dgm[:, 0]
        finite_mask = np.isfinite(pers)
        if not np.any(finite_mask):
            continue
        order = np.argsort(pers[finite_mask])[::-1][:top_per_cluster]
        for idx in order:
            real_idx = np.where(finite_mask)[0][idx]
            all_intervals.append((dgm[real_idx, 0], dgm[real_idx, 1]))

    if not all_intervals:
        print("[skip] Нет интервалов для объединённого баркода.")
        return

    # Sort by persistence descending
    all_intervals.sort(key=lambda x: x[1] - x[0], reverse=True)
    all_intervals = all_intervals[:max_total_bars]
    n_bars = len(all_intervals)

    finite_max = max((d for _, d in all_intervals if np.isfinite(d)), default=1.0)

    fig_h = max(3.0, n_bars * 0.095)
    fig, ax = plt.subplots(figsize=(9, fig_h))

    for i, (b, d) in enumerate(all_intervals):
        x2 = d if np.isfinite(d) else finite_max * 1.05
        ax.hlines(y=i, xmin=b, xmax=x2, colors=BARCODE_COLOR, linewidth=1.2)

    ax.set_ylim(-0.5, n_bars - 0.5)
    ax.margins(y=0)
    ax.set_yticks([])
    ax.set_xlabel("Значение фильтрации", fontsize=10)
    ax.set_ylabel("Индекс интервала", fontsize=10)
    ax.set_title("Штрих-код H₁ — общее пространство", fontsize=11)
    ax.invert_yaxis()
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout(pad=0.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close()
    print(f"Saved combined barcode: {out_path}")


def main():
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"ffmpeg: {ffmpeg_path}")
    ensure_dir(RESULTS_DIR)

    # ----------------------------------------------------------
    # ШАГ 1. Загрузка данных
    # ----------------------------------------------------------
    print("=" * 80)
    print("1. Загружаем CSV")
    csv_df = prepare_csv_with_file_stems(CSV_PATH)
    print(f"CSV rows: {len(csv_df)}")

    print("=" * 80)
    print("2. Выбираем .npy файлы эмбеддингов")
    selected_embedding_files = choose_embedding_files_for_subset(
        EMBEDDINGS_DIR, subset_size=SONG_SUBSET_SIZE,
        use_all_songs=USE_ALL_SONGS, random_seed=RANDOM_SEED,
    )
    print(f"Файлов: {len(selected_embedding_files)}")

    print("=" * 80)
    print("3. Собираем облако токенов")
    all_tokens, token_meta_df, selected_tracks_df = build_cloud_and_metadata_from_embedding_files(
        selected_embedding_files, csv_df, TOKEN_DURATION
    )
    print(f"Токенов: {all_tokens.shape[0]}, dim={all_tokens.shape[1]}")
    save_npy(os.path.join(RESULTS_DIR, "all_tokens_128d.npy"), all_tokens)
    token_meta_df.to_csv(os.path.join(RESULTS_DIR, "all_tokens_metadata.csv"),
                         index=False, encoding="utf-8-sig")
    selected_tracks_df.to_csv(os.path.join(RESULTS_DIR, "selected_tracks.csv"),
                               index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("4. PCA -> 30D")
    pca_data, pca_obj = apply_pca(all_tokens, pca_dim=PCA_DIM)
    save_npy(os.path.join(RESULTS_DIR, f"all_tokens_pca_{PCA_DIM}d.npy"), pca_data)

    print("=" * 80)
    print("5. Нормализация")
    data_for_tda, norm_suffix = apply_normalization(pca_data, normalize_mode=NORMALIZE_MODE)

    print("=" * 80)
    print("6. Дедупликация")
    unique_data, unique_indices, _ = make_unique_rows_with_index_map(data_for_tda)
    unique_meta = token_meta_df.iloc[unique_indices].reset_index(drop=True).copy()
    unique_meta["subset_idx"] = np.arange(len(unique_meta))
    save_npy(os.path.join(RESULTS_DIR, f"unique{norm_suffix}.npy"), unique_data)
    unique_meta.to_csv(os.path.join(RESULTS_DIR, f"unique{norm_suffix}_metadata.csv"),
                       index=False, encoding="utf-8-sig")

    # ----------------------------------------------------------
    # ЭТАП 1: КЛАСТЕРНЫЙ АНАЛИЗ
    # ----------------------------------------------------------
    print("\n" + "=" * 80)
    print("ЭТАП 1: КЛАСТЕРНЫЙ АНАЛИЗ")
    print("=" * 80)

    print("7. KMeans кластеризация")
    cluster_labels, n_clusters, cluster_centers = cluster_embeddings_kmeans(
        unique_data,
        target_cluster_size=CLUSTER_TARGET_SIZE,
        max_cluster_size=CLUSTER_MAX_SIZE,
        random_seed=RANDOM_SEED,
    )
    np.save(os.path.join(RESULTS_DIR, "cluster_labels.npy"), cluster_labels)
    pd.DataFrame({"unique_idx": np.arange(len(cluster_labels)),
                  "cluster": cluster_labels}).to_csv(
        os.path.join(RESULTS_DIR, "cluster_assignments.csv"),
        index=False, encoding="utf-8-sig")

    print(f"8. Выбираем {N_TOP_CLUSTERS} наиболее удалённых кластеров")
    top_cluster_ids = select_top_far_clusters(cluster_centers, n_top=N_TOP_CLUSTERS)
    print(f"Выбранные кластеры: {top_cluster_ids}")
    pd.DataFrame({"cluster_id": top_cluster_ids}).to_csv(
        os.path.join(RESULTS_DIR, "top_clusters.csv"), index=False, encoding="utf-8-sig")

    # t-SNE по кластерам
    print("9. t-SNE для кластеров")
    plot_tsne_clusters(
        unique_data, cluster_labels, top_cluster_ids,
        out_path=os.path.join(RESULTS_DIR, "tsne_clusters.png"),
        title=f"t-SNE — {N_TOP_CLUSTERS} удалённых кластеров",
    )

    # ----------------------------------------------------------
    # ЭТАП 1, шаги 2-7: скачиваем фрагменты, 52D признаки, STD, радары
    # ----------------------------------------------------------
    cluster_tda_dir = os.path.join(RESULTS_DIR, "cluster_tda")
    ensure_dir(cluster_tda_dir)
    cluster_features: Dict[int, np.ndarray] = {}
    cluster_typical_features: Dict[int, np.ndarray] = {}
    cluster_holes: Dict[int, List[Dict]] = {}
    cluster_dgm_h0: Dict[int, np.ndarray] = {}
    cluster_dgm_h1: Dict[int, np.ndarray] = {}
    cluster_tmp_audio = os.path.join(RESULTS_DIR, "tmp_audio_clusters")

    for c_id in top_cluster_ids:
        print(f"\n--- Кластер {c_id} ---")
        cluster_mask = cluster_labels == c_id
        cluster_unique_idx = np.where(cluster_mask)[0]
        cluster_points = unique_data[cluster_unique_idx]
        cluster_meta = unique_meta.iloc[cluster_unique_idx].copy().reset_index(drop=True)
        c_out = os.path.join(cluster_tda_dir, f"cluster_{c_id:04d}")
        ensure_dir(c_out)
        cluster_meta.to_csv(os.path.join(c_out, "cluster_meta.csv"),
                             index=False, encoding="utf-8-sig")

        # TDA
        holes_c, dgm_h0_c, dgm_h1_c = build_rips_and_get_holes(
            tda_points=cluster_points,
            tda_point_to_unique_idx=cluster_unique_idx,
            top_k=TOP_K_HOLES_PER_CLUSTER,
            maxdim=RIPS_MAXDIM,
            thresh=RIPS_THRESH,
            do_cocycles=RIPS_DO_COCYCLES,
            support_type=f"cluster_{c_id}_cocycle",
            point_role_name=f"cluster_{c_id}_point",
        )
        cluster_holes[c_id] = holes_c
        cluster_dgm_h0[c_id] = dgm_h0_c
        cluster_dgm_h1[c_id] = dgm_h1_c
        save_npy(os.path.join(c_out, "dgm_h0.npy"), dgm_h0_c)
        save_npy(os.path.join(c_out, "dgm_h1.npy"), dgm_h1_c)
        save_json(os.path.join(c_out, "holes.json"), holes_c)

        # Barcode
        plot_barcode(
            dgm_h1_c,
            os.path.join(c_out, f"barcode_h1_cluster{c_id}.png"),
            max_bars=BARCODE_TOP_PER_CLUSTER,
            title_suffix=f"cluster {c_id}",
        )
        plot_persistence_diagram(
            dgm_h0_c, dgm_h1_c,
            os.path.join(c_out, f"diagram_cluster{c_id}.png"),
        )

        # 52D признаки: скачиваем фрагменты дыр + типичных точек, потом удаляем
        hole_indices = collect_hole_indices(holes_c)
        typical_idx = find_typical_non_hole_central(
            cluster_points, holes_c,
            n_points=max(10, len(hole_indices))
        )
        # Типичные точки — переводим в глобальные индексы unique_meta
        typical_global = cluster_unique_idx[typical_idx].tolist() if len(typical_idx) > 0 else []

        print(f"  Скачиваем признаки для дыр кластера {c_id} ({len(hole_indices)} точек)...")
        X_holes, _ = download_features_for_indices_and_delete(
            hole_indices, unique_meta, ffmpeg_path, COOKIES_PATH, cluster_tmp_audio, N_JOBS_FEATURES
        )
        print(f"  Скачиваем признаки для типичных точек кластера {c_id}...")
        X_typical, _ = download_features_for_indices_and_delete(
            typical_global, unique_meta, ffmpeg_path, COOKIES_PATH, cluster_tmp_audio, N_JOBS_FEATURES
        )
        cluster_features[c_id] = X_holes
        cluster_typical_features[c_id] = X_typical

        np.save(os.path.join(c_out, "features_holes.npy"), X_holes)
        np.save(os.path.join(c_out, "features_typical.npy"), X_typical)
        gc.collect()

    # STD графики по группам фичей для 10 кластеров
    print("\n10. STD графики по группам фичей для 10 кластеров")
    std_dir = os.path.join(RESULTS_DIR, "cluster_std_plots")
    plot_cluster_feature_std_by_group(top_cluster_ids, cluster_features, std_dir)

    # Объединённый штрих-код H₁ всех кластеров (общее пространство)
    print("\n10b. Объединённый штрих-код H₁ всех кластеров")
    plot_combined_cluster_barcode(
        cluster_dgm_h1={cid: cluster_dgm_h1[cid] for cid in top_cluster_ids},
        out_path=os.path.join(RESULTS_DIR, "barcode_h1_combined_space.png"),
        top_per_cluster=5,
        max_total_bars=100,
    )

    # Радары: усреднённые значения по кластерам (по одному на группу фичей)
    print("11. Радары усреднённых значений по кластерам")
    radar_dir = os.path.join(RESULTS_DIR, "cluster_radars")
    radar_colors_cmap = _make_gradient_colors(len(top_cluster_ids), "plasma")
    cluster_group_colors = {c_id: radar_colors_cmap[i] for i, c_id in enumerate(top_cluster_ids)}
    cluster_feat_dict = {f"C{c_id}": cluster_features[c_id] for c_id in top_cluster_ids}
    cluster_color_dict = {f"C{c_id}": cluster_group_colors[c_id] for c_id in top_cluster_ids}
    plot_radar_per_feature_group(
        cluster_feat_dict,
        radar_dir,
        title_prefix="Средние значения по кластеру",
        group_colors=cluster_color_dict,
        cmap_name="plasma",
    )

    # Дендрограмма по кластерам (H0 и H1)
    print("12. Дендрограмма схожести топологий кластеров")
    dendro_dir = os.path.join(RESULTS_DIR, "cluster_dendrogram")
    plot_dendrogram(
        label_to_dgm_h0={f"C{c_id}": cluster_dgm_h0[c_id] for c_id in top_cluster_ids},
        label_to_dgm_h1={f"C{c_id}": cluster_dgm_h1[c_id] for c_id in top_cluster_ids},
        out_dir=dendro_dir,
        title_prefix="Кластеры",
        label_colors=None,
    )

    # Радары % отклонения самой долгоживущей дыры от типичных точек
    print("13. Радары % отклонения самой долгоживущей дыры кластера")
    hole_dev_dir = os.path.join(RESULTS_DIR, "cluster_hole_deviation_radars")
    holes_deviations: Dict[str, np.ndarray] = {}
    for cid in top_cluster_ids:
        holes_c = cluster_holes[cid]
        if not holes_c:
            continue

        top_holes = holes_c[:TOP_K_HOLES_FOR_CLUSTER_DEVIATION]

        hidxs = sorted(set(
            idx
            for hole in top_holes
            for idx in hole.get("vertex_indices", [])
        ))
        if not hidxs:
            continue

        X_holes_topk, _ = download_features_for_indices_and_delete(
            hidxs,
            unique_meta,
            ffmpeg_path,
            COOKIES_PATH,
            cluster_tmp_audio,
            N_JOBS_FEATURES,
        )

        X_typ = cluster_typical_features.get(cid, np.zeros((0, 52), dtype=np.float32))
        dev = compute_hole_normalized_deviation(X_holes_topk, X_typ)
        holes_deviations[f"C{cid}"] = dev
        gc.collect()

    if holes_deviations:
        plot_hole_deviation_radars(
            holes_deviations,
            typical_features=np.zeros((1, 52)),  # не используется напрямую
            out_dir=hole_dev_dir,
            title_prefix="Сравнение признаков самых устойчивых дыр и типичных представителей кластера",
        )
        
        cluster_dev_summary_dir = os.path.join(RESULTS_DIR, "cluster_hole_deviation_summary")
        plot_group_deviation_radars_normalized(
            label_to_dev=holes_deviations,
            out_dir=cluster_dev_summary_dir,
            colors_map={f"C{c_id}": cluster_group_colors[c_id] for c_id in top_cluster_ids if f"C{c_id}" in holes_deviations},
            title_prefix="Clusters top hole deviation",
        )

    # ----------------------------------------------------------
    # ЭТАП 2: ЖАНРОВЫЙ АНАЛИЗ
    # ----------------------------------------------------------
    print("\n" + "=" * 80)
    print("ЭТАП 2: ЖАНРОВЫЙ АНАЛИЗ")
    print("=" * 80)

    print("14. Разбиение по жанрам")
    csv_df_genre = assign_genre_to_tracks(csv_df, GENRE_ARTISTS)
    genre_labeled = csv_df_genre[csv_df_genre["genre"].notna()].copy()
    print(f"Треков с жанром: {len(genre_labeled)}")
    for g in GENRE_ARTISTS:
        cnt = (genre_labeled["genre"] == g).sum()
        print(f"  {g}: {cnt} треков в CSV")

    # Выбираем по SONGS_PER_GENRE песен на жанр
    genre_sample_df = sample_songs_per_genre(genre_labeled, n_per_genre=SONGS_PER_GENRE)
    genre_sample_df.to_csv(os.path.join(RESULTS_DIR, "genre_sample.csv"),
                            index=False, encoding="utf-8-sig")

    genres_unique = sorted(genre_sample_df["genre"].unique())
    genre_tda_dir = os.path.join(RESULTS_DIR, "genre_tda")
    ensure_dir(genre_tda_dir)
    genre_tmp_audio = os.path.join(RESULTS_DIR, "tmp_audio_genres")

    genre_dgm_h0: Dict[str, np.ndarray] = {}
    genre_dgm_h1: Dict[str, np.ndarray] = {}
    genre_holes: Dict[str, List[Dict]] = {}
    genre_hole_features: Dict[str, np.ndarray] = {}
    genre_typical_features: Dict[str, np.ndarray] = {}
    genre_embedding_files: Dict[str, List[str]] = {}

    for genre in genres_unique:
        print(f"\n--- Жанр: {genre} ---")
        genre_songs_df = genre_sample_df[genre_sample_df["genre"] == genre].copy()
        g_out = os.path.join(genre_tda_dir, sanitize_filename(genre))
        ensure_dir(g_out)

        # Собираем эмбеддинги для этого жанра
        stems = genre_songs_df["file_stem"].tolist()
        stems_set = set(stems)
        emb_files = [
            os.path.join(EMBEDDINGS_DIR, f"{s}.npy")
            for s in stems if os.path.exists(os.path.join(EMBEDDINGS_DIR, f"{s}.npy"))
        ]
        genre_embedding_files[genre] = emb_files

        if not emb_files:
            print(f"  [skip] Нет .npy файлов для жанра {genre}")
            continue

        # Строим облако токенов для жанра
        g_tokens, g_meta, _ = build_cloud_and_metadata_from_embedding_files(
            emb_files, genre_songs_df, TOKEN_DURATION
        )
        if g_tokens.shape[0] < 3:
            print(f"  [skip] Слишком мало токенов для жанра {genre}")
            continue

        # PCA + нормализация (используем тот же pca_obj)
        g_pca = pca_obj.transform(g_tokens)
        g_norm, _ = apply_normalization(g_pca, normalize_mode=NORMALIZE_MODE)
        g_unique, g_uni_idx, _ = make_unique_rows_with_index_map(g_norm)
        g_unique_meta = g_meta.iloc[g_uni_idx].reset_index(drop=True).copy()
        g_unique_meta["subset_idx"] = np.arange(len(g_unique_meta))
        g_unique_meta.to_csv(os.path.join(g_out, "meta.csv"),
                              index=False, encoding="utf-8-sig")

        # TDA
        g_holes, g_dgm_h0, g_dgm_h1 = build_rips_and_get_holes(
            tda_points=g_unique,
            tda_point_to_unique_idx=np.arange(len(g_unique), dtype=np.int64),
            top_k=TOP_K_HOLES,
            maxdim=RIPS_MAXDIM,
            thresh=RIPS_THRESH,
            do_cocycles=RIPS_DO_COCYCLES,
            support_type=f"genre_{genre}_cocycle",
            point_role_name=f"genre_{genre}_point",
        )
        genre_holes[genre] = g_holes
        genre_dgm_h0[genre] = g_dgm_h0
        genre_dgm_h1[genre] = g_dgm_h1
        save_npy(os.path.join(g_out, "dgm_h0.npy"), g_dgm_h0)
        save_npy(os.path.join(g_out, "dgm_h1.npy"), g_dgm_h1)
        save_json(os.path.join(g_out, "holes.json"), g_holes)

        # Barcode
        plot_barcode(
            g_dgm_h1,
            os.path.join(g_out, f"barcode_{sanitize_filename(genre)}.png"),
            max_bars=BARCODE_TOP_GENRE,
            title_suffix=genre,
        )
        plot_persistence_diagram(g_dgm_h0, g_dgm_h1,
                                  os.path.join(g_out, f"diagram_{sanitize_filename(genre)}.png"))

        # Жанровая статистика по дырам
        stats_df = compute_genre_hole_stats(g_holes, g_unique_meta, top_n=GENRE_TOP_HOLES)
        stats_df.to_csv(os.path.join(g_out, "hole_stats.csv"), index=False, encoding="utf-8-sig")
        print(f"  Дыр: {len(g_holes)}, статистика сохранена.")

        # 52D признаки дыр и типичных точек
        g_hole_indices = collect_hole_indices(g_holes)
        g_typical_idx = find_typical_non_hole_central(g_unique, g_holes, n_points=max(10, len(g_hole_indices)))
        g_typical_global = g_typical_idx.tolist() if len(g_typical_idx) > 0 else []

        print(f"  Признаки дыр жанра {genre} ({len(g_hole_indices)} точек)...")
        # Для жанровых точек нужен g_unique_meta, но у него нет youtube_id в общем смысле
        # Поэтому создаём временный meta с audio_path=None
        g_unique_meta["audio_path"] = None
        X_g_holes, _ = download_features_for_indices_and_delete(
            g_hole_indices, g_unique_meta, ffmpeg_path, COOKIES_PATH, genre_tmp_audio, N_JOBS_FEATURES
        )
        X_g_typical, _ = download_features_for_indices_and_delete(
            g_typical_global, g_unique_meta, ffmpeg_path, COOKIES_PATH, genre_tmp_audio, N_JOBS_FEATURES
        )
        genre_hole_features[genre] = X_g_holes
        genre_typical_features[genre] = X_g_typical
        np.save(os.path.join(g_out, "features_holes.npy"), X_g_holes)
        np.save(os.path.join(g_out, "features_typical.npy"), X_g_typical)
        gc.collect()

    # STD графики по группам признаков для жанров
    print("\n15a. STD графики по группам признаков для жанров")
    genre_std_dir = os.path.join(RESULTS_DIR, "genre_std_plots")
    # Собираем hole features по жанрам для STD
    genre_features_for_std = {g: genre_hole_features.get(g, np.zeros((0, 52), dtype=np.float32))
                               for g in genres_unique}
    plot_genre_feature_std_by_group(
        genres=genres_unique,
        genre_features=genre_features_for_std,
        out_dir=genre_std_dir,
        genre_colors=GENRE_COLORS,
    )

    # Дендрограмма по жанрам (H0 и H1)
    print("\n15. Дендрограмма схожести топологий жанров")
    genre_dendro_dir = os.path.join(RESULTS_DIR, "genre_dendrogram")
    plot_dendrogram(
        label_to_dgm_h0=genre_dgm_h0,
        label_to_dgm_h1=genre_dgm_h1,
        out_dir=genre_dendro_dir,
        title_prefix="Жанры",
        label_colors=None,
    )

    # t-SNE по жанрам
    print("16. t-SNE по жанрам")
    plot_tsne_genres(
        embedding_files_by_genre=genre_embedding_files,
        out_path=os.path.join(RESULTS_DIR, "tsne_genres.png"),
        pca_obj=pca_obj,
        genre_colors=GENRE_COLORS,
    )

    # Радар % отклонений дыр по жанрам (2 радара: среднее и макс по группе)
    print("17. Радары % отклонений по жанрам")
    genre_dev_dir = os.path.join(RESULTS_DIR, "genre_deviation_radars")
    genre_hole_deviations: Dict[str, np.ndarray] = {}
    for genre in genres_unique:
        X_holes_g = genre_hole_features.get(genre, np.zeros((0, 52), dtype=np.float32))
        X_typ_g = genre_typical_features.get(genre, np.zeros((0, 52), dtype=np.float32))
        genre_hole_deviations[genre] = compute_hole_normalized_deviation(X_holes_g, X_typ_g)
    if genre_hole_deviations:
        plot_group_deviation_radars_normalized(
            label_to_dev=genre_hole_deviations,
            out_dir=genre_dev_dir,
            colors_map=GENRE_COLORS,
            title_prefix="Genres hole deviation",
        )

    # ----------------------------------------------------------
    # ЭТАП 3: АНАЛИЗ ОТДЕЛЬНЫХ ПЕСЕН
    # ----------------------------------------------------------
    print("\n" + "=" * 80)
    print("ЭТАП 3: АНАЛИЗ ОТДЕЛЬНЫХ ПЕСЕН")
    print("=" * 80)

    print(f"18. Выбираем до {SONGS_PER_GENRE_LEVEL3} валидных песен из каждого жанра с добором при пропусках")
    song_tda_dir = os.path.join(RESULTS_DIR, "song_tda")
    ensure_dir(song_tda_dir)
    song_tmp_audio = os.path.join(RESULTS_DIR, "tmp_audio_songs")

    rng = np.random.RandomState(RANDOM_SEED)
    selected_songs: List[Dict] = []  # {genre, file_stem, youtube_id, artist, title}
    level3_genre_counts: Dict[str, int] = {}

    for genre in genres_unique:
        genre_df = genre_sample_df[genre_sample_df["genre"] == genre].drop_duplicates("file_stem")
        if genre_df.empty:
            level3_genre_counts[genre] = 0
            print(f"  {genre}: 0 песен (пустая жанровая группа)")
            continue

        genre_df = genre_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
        picked = []
        checked = 0
        for _, row in genre_df.iterrows():
            checked += 1
            stem = row["file_stem"]
            emb_path = os.path.join(EMBEDDINGS_DIR, f"{stem}.npy")
            if not os.path.exists(emb_path):
                continue
            try:
                embs = np.load(emb_path, mmap_mode="r")
                is_valid = (embs.ndim == 2 and embs.shape[0] >= 3)
            except Exception:
                is_valid = False
            if not is_valid:
                continue

            picked.append({
                "genre": genre,
                "file_stem": stem,
                "youtube_id": row["youtube_id"],
                "artist": row["artist"],
                "title": row["title"],
            })
            if len(picked) >= SONGS_PER_GENRE_LEVEL3:
                break

        selected_songs.extend(picked)
        level3_genre_counts[genre] = len(picked)
        print(f"  {genre}: {len(picked)} песен попало в группу после проверки {checked} кандидатов")

    pd.DataFrame(selected_songs).to_csv(
        os.path.join(song_tda_dir, "selected_songs.csv"),
        index=False, encoding="utf-8-sig")
    print(f"Всего выбранных песен: {len(selected_songs)}")
    print("Количество песен, попавших в жанровые группы для 3 уровня:")
    for genre in genres_unique:
        print(f"  {genre}: {level3_genre_counts.get(genre, 0)}")

    # TDA для каждой песни отдельно
    song_dgm_h0: Dict[str, np.ndarray] = {}
    song_dgm_h1: Dict[str, np.ndarray] = {}
    song_embeddings_tsne: Dict[str, Tuple[np.ndarray, str]] = {}
    song_timeline_rows = []
    for song_info in selected_songs:
        stem = song_info["file_stem"]
        genre = song_info["genre"]
        label = f"{stem[:24]} | {genre}"
        emb_path = os.path.join(EMBEDDINGS_DIR, f"{stem}.npy")
        if not os.path.exists(emb_path):
            print(f"  [skip] {stem} — нет .npy")
            continue
        try:
            embs = np.load(emb_path).astype(np.float32)
        except Exception:
            continue
        if embs.ndim != 2 or embs.shape[0] < 3:
            continue

        song_embeddings_tsne[label] = (embs, genre)

        # PCA + нормализация
        s_pca = pca_obj.transform(embs)
        s_norm, _ = apply_normalization(s_pca, normalize_mode=NORMALIZE_MODE)
        s_unique, s_uni_idx, _ = make_unique_rows_with_index_map(s_norm)
        if len(s_unique) < 3:
            continue

        s_out = os.path.join(song_tda_dir, sanitize_filename(stem))
        ensure_dir(s_out)

        s_holes, s_dgm_h0, s_dgm_h1 = build_rips_and_get_holes(
            tda_points=s_unique,
            tda_point_to_unique_idx=np.arange(len(s_unique), dtype=np.int64),
            top_k=TOP_K_HOLES,
            maxdim=RIPS_MAXDIM,
            thresh=RIPS_THRESH,
            do_cocycles=RIPS_DO_COCYCLES,
            support_type=f"song_{stem}_cocycle",
            point_role_name=f"song_{stem}_point",
        )
        song_dgm_h0[label] = s_dgm_h0
        song_dgm_h1[label] = s_dgm_h1
        save_npy(os.path.join(s_out, "dgm_h0.npy"), s_dgm_h0)
        save_npy(os.path.join(s_out, "dgm_h1.npy"), s_dgm_h1)
        save_json(os.path.join(s_out, "holes.json"), s_holes)
        analyze_song_hole_positions(
            holes=s_holes,
            n_tokens_total=len(s_unique),
            out_csv_path=os.path.join(s_out, "hole_positions_normalized.csv"),
        )
        s_intervals = build_song_hole_intervals(
            holes=s_holes,
            n_tokens_total=len(s_unique),
            only_largest_hole=True,
        )

        song_timeline_rows.append({
            "label": label,
            "genre": genre,
            "file_stem": stem,
            "intervals": s_intervals,
        })

        # Barcode для песни
        plot_barcode(
            s_dgm_h1,
            os.path.join(s_out, f"barcode_{sanitize_filename(stem)}.png"),
            max_bars=50,
            title_suffix=f"{song_info['artist']} — {song_info['title']} [{genre}]",
        )
        # Метаданные
        pd.DataFrame([song_info]).to_csv(
            os.path.join(s_out, "song_info.csv"), index=False, encoding="utf-8-sig")
        gc.collect()

    # Дендрограмма по всем песням (H0 и H1)
    song_timeline_dir = os.path.join(RESULTS_DIR, "song_hole_timelines")
    ensure_dir(song_timeline_dir)

    plot_song_hole_timelines(
        song_rows=song_timeline_rows,
        out_path=os.path.join(song_timeline_dir, "all_songs_hole_timeline.png"),
        genre_colors=GENRE_COLORS,
    )

    save_song_hole_intervals_table(
        song_rows=song_timeline_rows,
        out_csv_path=os.path.join(song_timeline_dir, "all_songs_hole_intervals.csv"),
    )
    print("\n19. Дендрограмма схожести топологий песен")
    song_dendro_dir = os.path.join(RESULTS_DIR, "song_dendrogram")
    # Цвета подписей по жанрам
    song_label_colors = {}
    for song_info in selected_songs:
        lbl = song_info["file_stem"][:30]
        song_label_colors[lbl] = GENRE_COLORS.get(song_info["genre"], "#888888")
    plot_dendrogram(
        label_to_dgm_h0=song_dgm_h0,
        label_to_dgm_h1=song_dgm_h1,
        out_dir=song_dendro_dir,
        title_prefix="Дендрограмма сравнения отдельных композиций",
        label_colors=None,
    )

    # t-SNE по отдельным песням
    print("20. t-SNE по отдельным песням")
    plot_tsne_songs(
        song_embeddings=song_embeddings_tsne,
        out_path=os.path.join(RESULTS_DIR, "tsne_songs.png"),
        pca_obj=pca_obj,
        genre_colors=GENRE_COLORS,
    )

    # Сохраняем метаданные и эмбеддинги выбранных песен
    print("21. Сохраняем метаданные выбранных песен")
    pd.DataFrame(selected_songs).to_csv(
        os.path.join(RESULTS_DIR, "selected_songs_final.csv"),
        index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print(f"ГОТОВО. Результаты: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
