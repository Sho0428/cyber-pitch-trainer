from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import librosa
import numpy as np
from scipy.signal import medfilt
import os
import requests
import uuid
import soundfile as sf
import yt_dlp
import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = os.path.join(BASE_DIR, "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)


class UrlRequest(BaseModel):
    url: str


# =====================================================
#  音源解析（既存機能）
# =====================================================
def convert_and_load_audio(file_path):
    sr = 22050
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    wav_path = os.path.splitext(file_path)[0] + "_converted.wav"
    sf.write(wav_path, y, sr)
    return y, sr, wav_path


def process_audio_file(file_path, manual_bpm=116.0):
    y, sr, wav_path = convert_and_load_audio(file_path)
    duration = float(len(y) / sr)
    hop_length = 512
    frame_time = hop_length / sr

    if manual_bpm and manual_bpm > 0:
        bpm = manual_bpm
    else:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if isinstance(tempo, (list, np.ndarray)) else float(tempo)
        if bpm <= 0:
            bpm = 120.0

    sixteenth_note_dur = 60.0 / (bpm * 4.0)
    eighth_note_dur = 60.0 / (bpm * 2.0)

    y_harmonic, _ = librosa.effects.hpss(y)
    rms_raw = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(y=y_harmonic, hop_length=hop_length)[0]
    rms_max = np.maximum(rms_raw, rms_harm)

    active_rms = rms_max[rms_max > 0]
    if len(active_rms) > 0:
        auto_rms_threshold = np.percentile(active_rms, 10) * 0.5
    else:
        auto_rms_threshold = np.mean(rms_max) * 0.05

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C6'),
        sr=sr,
        hop_length=hop_length,
        fill_na=0
    )

    midi_notes = librosa.hz_to_midi(f0)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    valid_probs = voiced_probs[voiced_probs > 0]
    median_prob = float(np.median(valid_probs)) if len(valid_probs) > 0 else 0.0
    auto_prob_threshold = max(0.05, min(0.20, median_prob * 0.4))

    cleaned = np.where((voiced_probs >= auto_prob_threshold) & (rms_max > auto_rms_threshold) & (midi_notes > 0), midi_notes, 0)
    cleaned = np.nan_to_num(cleaned, nan=0)

    filled_notes = np.copy(cleaned)
    max_gap_frames = max(2, int(eighth_note_dur / frame_time))

    gap_len = 0
    for i in range(len(cleaned)):
        if cleaned[i] == 0:
            gap_len += 1
        else:
            if 0 < gap_len <= max_gap_frames and (i - gap_len - 1) >= 0:
                prev_val = cleaned[i - gap_len - 1]
                next_val = cleaned[i]
                if prev_val > 0 and next_val > 0:
                    interp_vals = np.linspace(prev_val, next_val, gap_len + 2)[1:-1]
                    filled_notes[i - gap_len: i] = interp_vals
            gap_len = 0

    kernel_size = max(3, int(sixteenth_note_dur / frame_time))
    if kernel_size % 2 == 0:
        kernel_size += 1

    filtered = medfilt(filled_notes, kernel_size=kernel_size)
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.023

    notes_data = []
    current_bar = None

    for t, note in zip(times, filtered):
        if note > 0:
            rounded_midi = int(round(note))
            if current_bar is None:
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
            elif current_bar["midi"] == rounded_midi and (t - (current_bar["time"] + current_bar["duration"])) < (dt * 2.5):
                current_bar["duration"] = round(float(t + dt - current_bar["time"]), 3)
            else:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
        else:
            if current_bar is not None:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = None

    if current_bar is not None and current_bar["duration"] >= 0.08:
        notes_data.append(current_bar)

    return duration, notes_data, wav_path, round(bpm, 1)


# =====================================================
#  pitch_karaoke_v2.py 採点・表現力解析ロジック
# =====================================================
FULL_SCORE_CENTS = 25.0
ZERO_SCORE_CENTS = 100.0
ONSET_GRACE = 0.10

EXPR_MIN_ACC = 0.60
VIB_RATE = (4.5, 8.5)
VIB_MIN_DEPTH = 40.0
VIB_MAX_DEPTH = 400.0
VIB_MIN_SEC = 0.5
SCOOP_MIN_CENTS = 70.0
SCOOP_MAX_CENTS = 300.0
SCOOP_MAX_SEC = 0.4
FALL_MIN_CENTS = 100.0
FALL_MAX_CENTS = 600.0
FALL_SEC = 0.35
BONUS_VIB, CAP_VIB = 1.0, 5.0
BONUS_SCOOP, CAP_SCOOP = 0.5, 2.0
BONUS_FALL, CAP_FALL = 0.5, 2.0


def fold_diff(m, target):
    return ((m - target + 6.0) % 12.0) - 6.0


def rank_of(score):
    for th, r in [(90, "S"), (80, "A"), (70, "B"), (60, "C")]:
        if score >= th:
            return r
    return "D"


def to_uniform(ts, cs, t0, t1, dt=0.02, max_gap=0.12):
    grid = np.arange(t0, t1, dt)
    if len(ts) < 2 or len(grid) == 0:
        return grid, np.full(len(grid), np.nan)
    idx = np.searchsorted(ts, grid)
    i1 = np.clip(idx, 1, len(ts) - 1)
    i0 = i1 - 1
    gap = ts[i1] - ts[i0]
    w = (grid - ts[i0]) / np.maximum(gap, 1e-9)
    val = cs[i0] + (cs[i1] - cs[i0]) * w
    valid = (idx > 0) & (idx < len(ts)) & (gap <= max_gap) & (grid >= ts[0]) & (grid <= ts[-1])
    val = np.where(valid, val, np.nan)
    return grid, val


def detect_vibrato(ts, cs, t0, t1):
    grid, v = to_uniform(ts, cs, t0, t1)
    if len(grid) < int(VIB_MIN_SEC / 0.02):
        return None
    valid = ~np.isnan(v)
    if valid.mean() < 0.8 or valid.sum() < 10:
        return None
    v = np.interp(grid, grid[valid], v[valid])
    x = np.arange(len(v)) * 0.02
    r = v - np.polyval(np.polyfit(x, v, 2), x)
    r = r - r.mean()
    n = len(r)
    win = np.hanning(n)
    nfft = 1024
    F = np.abs(np.fft.rfft(r * win, nfft))
    freqs = np.fft.rfftfreq(nfft, 0.02)
    band = (freqs >= VIB_RATE[0]) & (freqs <= VIB_RATE[1])
    k = int(np.argmax(np.where(band, F, 0.0)))
    f0 = float(freqs[k])
    depth = 2.0 * (2.0 * F[k] / np.sum(win))
    pw = F ** 2
    tot = pw[(freqs >= 1.0) & (freqs <= 12.0)].sum() + 1e-9
    conc = float(pw[(freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)].sum() / tot)
    cycles = f0 * n * 0.02
    if not (VIB_MIN_DEPTH <= depth <= VIB_MAX_DEPTH and conc >= 0.4 and cycles >= 2.5):
        return None
    rate_s = 1.0 - min(abs(f0 - 6.2) / 2.3, 1.0)
    depth_s = 1.0 - min(abs(depth - 100.0) / 100.0, 1.0)
    quality = 0.4 + 0.6 * (0.5 * rate_s + 0.5 * depth_s)
    return {'rate': f0, 'depth': float(depth), 'conc': conc, 'quality': float(quality)}


def detect_scoop(ts, cs, note_start, prev_ok):
    if not prev_ok:
        return None
    sel = (ts >= note_start - 0.08) & (ts <= note_start + SCOOP_MAX_SEC + 0.1)
    t, c = ts[sel], cs[sel]
    if len(t) < 5:
        return None
    c0 = float(np.median(c[:3]))
    if not (-SCOOP_MAX_CENTS <= c0 <= -SCOOP_MIN_CENTS):
        return None
    inn = np.where(np.abs(c) <= 40.0)[0]
    if len(inn) == 0:
        return None
    j = int(inn[0])
    t_reach = float(t[j] - t[0])
    if not (0.06 <= t_reach <= SCOOP_MAX_SEC):
        return None
    if j < 2 or np.max(np.diff(t[:j + 1])) > 0.12:
        return None
    seg = c[:j + 1]
    if (np.diff(seg) >= -8.0).mean() < 0.7:
        return None
    if seg[-1] - seg[0] < SCOOP_MIN_CENTS * 0.8:
        return None
    return {'from': c0, 'sec': t_reach}


def detect_fall(ts, cs, note_start, note_end, next_gap):
    if note_end - note_start < 0.5 or next_gap < 0.10:
        return None
    sel = (ts >= note_end - 0.8) & (ts <= note_end + 0.12)
    t, c = ts[sel], cs[sel]
    if len(t) < 8:
        return None
    hold = c[(t >= note_end - 0.8) & (t <= note_end - FALL_SEC)]
    tail = c[t >= note_end - 0.12]
    if len(hold) < 3 or len(tail) < 2:
        return None
    hold_lv = float(np.median(hold))
    tail_lv = float(np.median(tail[-3:]))
    drop = hold_lv - tail_lv
    if abs(hold_lv) > 60.0 or not (FALL_MIN_CENTS <= drop <= FALL_MAX_CENTS):
        return None
    fall_part = c[t >= note_end - FALL_SEC]
    if len(fall_part) < 4 or (np.diff(fall_part) <= 8.0).mean() < 0.7:
        return None
    return {'drop': drop}


def analyze_note(ts, cs, note, prev, nxt):
    res = {'vib': None, 'scoop': None, 'fall': None, 'std': None}
    s, e = note['start'], note['end']
    m = (ts >= s - 0.3) & (ts <= e + 0.25)
    t, c = ts[m], cs[m]
    if len(t) < 5:
        return res
    mm = (t >= s + 0.15) & (t <= e - 0.05)
    if mm.sum() >= 5:
        cc = c[mm]
        res['std'] = float(np.median(np.abs(cc - np.median(cc))) * 1.4826)
    prev_ok = (prev is None) or (s - prev['end'] > 0.05) or (prev['midi'] >= note['midi'])
    next_gap = (nxt['start'] - e) if nxt is not None else 9.9
    res['fall'] = detect_fall(t, c, s, e, next_gap)
    vib_end = e - 0.02 - (FALL_SEC + 0.05 if res['fall'] else 0.0)
    res['vib'] = detect_vibrato(t, c, s + 0.15, vib_end)
    res['scoop'] = detect_scoop(t, c, s, prev_ok)
    return res


def score_with_v2(starts, ends, mids, ts, m_arr, valid, latency, shift):
    if len(starts) == 0 or len(ts) == 0:
        return 0.0
    gt = ts - latency
    idx = np.searchsorted(starts, gt, side='right') - 1
    idc = np.clip(idx, 0, len(starts) - 1)
    active = (idx >= 0) & (gt < ends[idc])
    elapsed = gt - starts[idc]
    diff = fold_diff(m_arr, mids[idc] + shift)
    a = np.abs(diff) * 100.0
    sc = np.clip(1.0 - (a - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS), 0.0, 1.0)
    sc = np.where(valid, sc, 0.0)
    count = active & ~((elapsed < ONSET_GRACE) & (sc == 0.0))
    k = int(count.sum())
    return 100.0 * float(sc[count].sum()) / k if k > 0 else 0.0


class NoteV2(BaseModel):
    midi: float
    time: float
    duration: float


class FrameV2(BaseModel):
    ts: float
    smooth: float | None
    raw: float | None


class ScoreV2Request(BaseModel):
    notes: list[NoteV2]
    frames: list[FrameV2]
    latency: float = 0.15
    key_transpose: int = 0


@app.post("/api/score-v2")
def evaluate_score_v2(req: ScoreV2Request):
    if len(req.notes) == 0 or len(req.frames) < 5:
        return {
            "base": 0.0, "bonus": 0.0, "total": 0.0, "rank": "D",
            "voiced": 0.0, "stab": 0.0, "expr": 0.0, "med": 0.0,
            "counts": {"vib": 0, "scoop": 0, "fall": 0},
            "bonuses": {"vib": 0.0, "scoop": 0.0, "fall": 0.0},
            "note_results": [], "fit": None
        }

    notes = []
    for n in req.notes:
        notes.append({
            "start": float(n.time),
            "end": float(n.time + n.duration),
            "midi": float(n.midi + req.key_transpose),
            "sum": 0.0,
            "cnt": 0,
            "tech": {},
            "std": None
        })

    starts = np.array([n["start"] for n in notes])
    ends = np.array([n["end"] for n in notes])
    mids = np.array([n["midi"] for n in notes])

    ts = np.array([f.ts for f in req.frames], dtype=float)
    valid = np.array([f.smooth is not None for f in req.frames], dtype=bool)
    m_arr = np.array([f.smooth if f.smooth is not None else 0.0 for f in req.frames], dtype=float)

    gt_arr = ts - req.latency
    total_sum = 0.0
    total_cnt = 0
    n_voiced = 0
    diffs = []

    for gt, sm, is_val in zip(gt_arr, m_arr, valid):
        idx = int(np.searchsorted(starts, gt, side='right')) - 1
        if 0 <= idx < len(notes) and gt < ends[idx]:
            n = notes[idx]
            elapsed = gt - n["start"]
            if not is_val:
                s = 0.0
            else:
                d = fold_diff(sm, n["midi"])
                ac = abs(d) * 100.0
                if ac <= FULL_SCORE_CENTS:
                    s = 1.0
                elif ac >= ZERO_SCORE_CENTS:
                    s = 0.0
                else:
                    s = 1.0 - (ac - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS)

            if not (elapsed < ONSET_GRACE and s == 0.0):
                n["sum"] += s
                n["cnt"] += 1
                total_sum += s
                total_cnt += 1
                if is_val:
                    n_voiced += 1
                    diffs.append(fold_diff(sm, n["midi"]) * 100.0)

    # 表現力解析（rawトレースを使用）
    raw_pts = [(f.ts - req.latency, f.raw) for f in req.frames if f.raw is not None]
    raw_ts = np.array([p[0] for p in raw_pts], dtype=float) if raw_pts else np.array([])
    raw_m = np.array([p[1] for p in raw_pts], dtype=float) if raw_pts else np.array([])

    bonus = {"vib": 0.0, "scoop": 0.0, "fall": 0.0}
    counts = {"vib": 0, "scoop": 0, "fall": 0}

    for i, n in enumerate(notes):
        if len(raw_ts) >= 5:
            sel = (raw_ts >= n["start"] - 0.35) & (raw_ts <= n["end"] + 0.3)
            if sel.sum() >= 5:
                t_sub = raw_ts[sel]
                c_sub = fold_diff(raw_m[sel], n["midi"]) * 100.0
                keep = np.abs(c_sub) <= 450.0
                t_sub, c_sub = t_sub[keep], c_sub[keep]
                if len(t_sub) >= 5:
                    prev_n = notes[i - 1] if i > 0 else None
                    next_n = notes[i + 1] if i + 1 < len(notes) else None
                    res = analyze_note(t_sub, c_sub, n, prev_n, next_n)
                    n["std"] = res["std"]
                    acc = n["sum"] / n["cnt"] if n["cnt"] > 0 else 0.0
                    if acc >= EXPR_MIN_ACC:
                        if res["vib"]:
                            bonus["vib"] = min(CAP_VIB, bonus["vib"] + BONUS_VIB * res["vib"]["quality"])
                            counts["vib"] += 1
                            n["tech"]["vib"] = True
                        if res["scoop"]:
                            bonus["scoop"] = min(CAP_SCOOP, bonus["scoop"] + BONUS_SCOOP)
                            counts["scoop"] += 1
                            n["tech"]["scoop"] = True
                        if res["fall"]:
                            bonus["fall"] = min(CAP_FALL, bonus["fall"] + BONUS_FALL)
                            counts["fall"] += 1
                            n["tech"]["fall"] = True

    base = 100.0 * total_sum / total_cnt if total_cnt > 0 else 0.0
    bonus_total = sum(bonus.values())
    total = min(100.0, base + bonus_total)
    vr = (n_voiced / total_cnt * 100.0) if total_cnt > 0 else 0.0

    stds = [n["std"] for n in notes if n["std"] is not None and not n["tech"].get("vib")]
    stab = max(0.0, min(1.0, 1.0 - (float(np.mean(stds)) - 10.0) / 30.0)) * 100.0 if stds else 0.0
    cap_all = CAP_VIB + CAP_SCOOP + CAP_FALL
    expr = 100.0 * bonus_total / cap_all
    med = float(np.median(diffs)) if diffs else 0.0

    # 最適キー・遅延の自動探索 (compute_fit)
    base_mids = np.array([n.midi for n in req.notes], dtype=float)
    cur_fit_score = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, req.latency, req.key_transpose)
    best = (cur_fit_score, req.latency, req.key_transpose)
    for shift in range(-6, 7):
        for lat in np.arange(0.0, 0.62, 0.02):
            sc = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, float(lat), shift)
            if sc > best[0] + 1e-9:
                best = (sc, float(lat), shift)

    fit_result = None
    if best[0] - cur_fit_score >= 3.0:
        fit_result = {
            "cur": round(cur_fit_score, 1),
            "score": round(best[0], 1),
            "latency": round(best[1], 2),
            "shift": int(best[2])
        }

    note_results = []
    for n in notes:
        acc = (n["sum"] / n["cnt"]) if n["cnt"] > 0 else 0.0
        note_results.append({
            "acc": round(acc, 3),
            "tech": n["tech"]
        })

    return {
        "base": round(base, 1),
        "bonus": round(bonus_total, 1),
        "total": round(total, 1),
        "rank": rank_of(total),
        "voiced": round(vr, 1),
        "stab": round(stab, 1),
        "expr": round(expr, 1),
        "med": round(med, 1),
        "counts": counts,
        "bonuses": {k: round(v, 1) for k, v in bonus.items()},
        "note_results": note_results,
        "fit": fit_result
    }


@app.get("/")
def read_index():
    index_path = os.path.join(BASE_DIR, "index.html")
    return FileResponse(index_path)


@app.get("/songs.json")
def get_songs_json():
    songs_path = os.path.join(BASE_DIR, "songs.json")
    if os.path.exists(songs_path):
        return FileResponse(songs_path)
    else:
        raise HTTPException(status_code=404, detail=f"songs.json not found at {songs_path}")


@app.post("/api/upload-file")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    saved_path = os.path.join(TEMP_DIR, f"{file_id}{ext}")

    with open(saved_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        duration, notes, processed_wav_path, bpm = process_audio_file(saved_path)
        filename = os.path.basename(processed_wav_path)
        return {
            "status": "success",
            "audio_url": f"/temp_audio/{filename}",
            "duration": duration,
            "bpm": bpm,
            "notes": notes
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析エラー: {str(e)}")


@app.post("/api/load-url")
def load_from_url(req: UrlRequest):
    url = req.url
    file_id = str(uuid.uuid4())

    try:
        if "youtube.com" in url or "youtu.be" in url:
            output_template = os.path.join(TEMP_DIR, f"{file_id}.%(ext)s")
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            ydl_opts = {
                'format': 'bestaudio/best',
                'outtmpl': output_template,
                'quiet': True,
                'no_warnings': True,
                'noplaylist': True,
                'ffmpeg_location': ffmpeg_exe,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                }],
                'http_headers': {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                }
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            audio_from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import librosa
import numpy as np
from scipy.signal import medfilt
import os
import requests
import uuid
import soundfile as sf
import yt_dlp
import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = os.path.join(BASE_DIR, "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)


class UrlRequest(BaseModel):
    url: str


# =====================================================
#  音源解析（既存機能）
# =====================================================
def convert_and_load_audio(file_path):
    sr = 22050
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    wav_path = os.path.splitext(file_path)[0] + "_converted.wav"
    sf.write(wav_path, y, sr)
    return y, sr, wav_path


def process_audio_file(file_path, manual_bpm=116.0):
    y, sr, wav_path = convert_and_load_audio(file_path)
    duration = float(len(y) / sr)
    hop_length = 512
    frame_time = hop_length / sr

    if manual_bpm and manual_bpm > 0:
        bpm = manual_bpm
    else:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if isinstance(tempo, (list, np.ndarray)) else float(tempo)
        if bpm <= 0:
            bpm = 120.0

    sixteenth_note_dur = 60.0 / (bpm * 4.0)
    eighth_note_dur = 60.0 / (bpm * 2.0)

    y_harmonic, _ = librosa.effects.hpss(y)
    rms_raw = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(y=y_harmonic, hop_length=hop_length)[0]
    rms_max = np.maximum(rms_raw, rms_harm)

    active_rms = rms_max[rms_max > 0]
    if len(active_rms) > 0:
        auto_rms_threshold = np.percentile(active_rms, 10) * 0.5
    else:
        auto_rms_threshold = np.mean(rms_max) * 0.05

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C6'),
        sr=sr,
        hop_length=hop_length,
        fill_na=0
    )

    midi_notes = librosa.hz_to_midi(f0)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    valid_probs = voiced_probs[voiced_probs > 0]
    median_prob = float(np.median(valid_probs)) if len(valid_probs) > 0 else 0.0
    auto_prob_threshold = max(0.05, min(0.20, median_prob * 0.4))

    cleaned = np.where((voiced_probs >= auto_prob_threshold) & (rms_max > auto_rms_threshold) & (midi_notes > 0), midi_notes, 0)
    cleaned = np.nan_to_num(cleaned, nan=0)

    filled_notes = np.copy(cleaned)
    max_gap_frames = max(2, int(eighth_note_dur / frame_time))

    gap_len = 0
    for i in range(len(cleaned)):
        if cleaned[i] == 0:
            gap_len += 1
        else:
            if 0 < gap_len <= max_gap_frames and (i - gap_len - 1) >= 0:
                prev_val = cleaned[i - gap_len - 1]
                next_val = cleaned[i]
                if prev_val > 0 and next_val > 0:
                    interp_vals = np.linspace(prev_val, next_val, gap_len + 2)[1:-1]
                    filled_notes[i - gap_len: i] = interp_vals
            gap_len = 0

    kernel_size = max(3, int(sixteenth_note_dur / frame_time))
    if kernel_size % 2 == 0:
        kernel_size += 1

    filtered = medfilt(filled_notes, kernel_size=kernel_size)
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.023

    notes_data = []
    current_bar = None

    for t, note in zip(times, filtered):
        if note > 0:
            rounded_midi = int(round(note))
            if current_bar is None:
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
            elif current_bar["midi"] == rounded_midi and (t - (current_bar["time"] + current_bar["duration"])) < (dt * 2.5):
                current_bar["duration"] = round(float(t + dt - current_bar["time"]), 3)
            else:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
        else:
            if current_bar is not None:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = None

    if current_bar is not None and current_bar["duration"] >= 0.08:
        notes_data.append(current_bar)

    return duration, notes_data, wav_path, round(bpm, 1)


# =====================================================
#  pitch_karaoke_v2.py 採点・表現力解析ロジック
# =====================================================
FULL_SCORE_CENTS = 25.0
ZERO_SCORE_CENTS = 100.0
ONSET_GRACE = 0.10

EXPR_MIN_ACC = 0.60
VIB_RATE = (4.5, 8.5)
VIB_MIN_DEPTH = 40.0
VIB_MAX_DEPTH = 400.0
VIB_MIN_SEC = 0.5
SCOOP_MIN_CENTS = 70.0
SCOOP_MAX_CENTS = 300.0
SCOOP_MAX_SEC = 0.4
FALL_MIN_CENTS = 100.0
FALL_MAX_CENTS = 600.0
FALL_SEC = 0.35
BONUS_VIB, CAP_VIB = 1.0, 5.0
BONUS_SCOOP, CAP_SCOOP = 0.5, 2.0
BONUS_FALL, CAP_FALL = 0.5, 2.0


def fold_diff(m, target):
    return ((m - target + 6.0) % 12.0) - 6.0


def rank_of(score):
    for th, r in [(90, "S"), (80, "A"), (70, "B"), (60, "C")]:
        if score >= th:
            return r
    return "D"


def to_uniform(ts, cs, t0, t1, dt=0.02, max_gap=0.12):
    grid = np.arange(t0, t1, dt)
    if len(ts) < 2 or len(grid) == 0:
        return grid, np.full(len(grid), np.nan)
    idx = np.searchsorted(ts, grid)
    i1 = np.clip(idx, 1, len(ts) - 1)
    i0 = i1 - 1
    gap = ts[i1] - ts[i0]
    w = (grid - ts[i0]) / np.maximum(gap, 1e-9)
    val = cs[i0] + (cs[i1] - cs[i0]) * w
    valid = (idx > 0) & (idx < len(ts)) & (gap <= max_gap) & (grid >= ts[0]) & (grid <= ts[-1])
    val = np.where(valid, val, np.nan)
    return grid, val


def detect_vibrato(ts, cs, t0, t1):
    grid, v = to_uniform(ts, cs, t0, t1)
    if len(grid) < int(VIB_MIN_SEC / 0.02):
        return None
    valid = ~np.isnan(v)
    if valid.mean() < 0.8 or valid.sum() < 10:
        return None
    v = np.interp(grid, grid[valid], v[valid])
    x = np.arange(len(v)) * 0.02
    r = v - np.polyval(np.polyfit(x, v, 2), x)
    r = r - r.mean()
    n = len(r)
    win = np.hanning(n)
    nfft = 1024
    F = np.abs(np.fft.rfft(r * win, nfft))
    freqs = np.fft.rfftfreq(nfft, 0.02)
    band = (freqs >= VIB_RATE[0]) & (freqs <= VIB_RATE[1])
    k = int(np.argmax(np.where(band, F, 0.0)))
    f0 = float(freqs[k])
    depth = 2.0 * (2.0 * F[k] / np.sum(win))
    pw = F ** 2
    tot = pw[(freqs >= 1.0) & (freqs <= 12.0)].sum() + 1e-9
    conc = float(pw[(freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)].sum() / tot)
    cycles = f0 * n * 0.02
    if not (VIB_MIN_DEPTH <= depth <= VIB_MAX_DEPTH and conc >= 0.4 and cycles >= 2.5):
        return None
    rate_s = 1.0 - min(abs(f0 - 6.2) / 2.3, 1.0)
    depth_s = 1.0 - min(abs(depth - 100.0) / 100.0, 1.0)
    quality = 0.4 + 0.6 * (0.5 * rate_s + 0.5 * depth_s)
    return {'rate': f0, 'depth': float(depth), 'conc': conc, 'quality': float(quality)}


def detect_scoop(ts, cs, note_start, prev_ok):
    if not prev_ok:
        return None
    sel = (ts >= note_start - 0.08) & (ts <= note_start + SCOOP_MAX_SEC + 0.1)
    t, c = ts[sel], cs[sel]
    if len(t) < 5:
        return None
    c0 = float(np.median(c[:3]))
    if not (-SCOOP_MAX_CENTS <= c0 <= -SCOOP_MIN_CENTS):
        return None
    inn = np.where(np.abs(c) <= 40.0)[0]
    if len(inn) == 0:
        return None
    j = int(inn[0])
    t_reach = float(t[j] - t[0])
    if not (0.06 <= t_reach <= SCOOP_MAX_SEC):
        return None
    if j < 2 or np.max(np.diff(t[:j + 1])) > 0.12:
        return None
    seg = c[:j + 1]
    if (np.diff(seg) >= -8.0).mean() < 0.7:
        return None
    if seg[-1] - seg[0] < SCOOP_MIN_CENTS * 0.8:
        return None
    return {'from': c0, 'sec': t_reach}


def detect_fall(ts, cs, note_start, note_end, next_gap):
    if note_end - note_start < 0.5 or next_gap < 0.10:
        return None
    sel = (ts >= note_end - 0.8) & (ts <= note_end + 0.12)
    t, c = ts[sel], cs[sel]
    if len(t) < 8:
        return None
    hold = c[(t >= note_end - 0.8) & (t <= note_end - FALL_SEC)]
    tail = c[t >= note_end - 0.12]
    if len(hold) < 3 or len(tail) < 2:
        return None
    hold_lv = float(np.median(hold))
    tail_lv = float(np.median(tail[-3:]))
    drop = hold_lv - tail_lv
    if abs(hold_lv) > 60.0 or not (FALL_MIN_CENTS <= drop <= FALL_MAX_CENTS):
        return None
    fall_part = c[t >= note_end - FALL_SEC]
    if len(fall_part) < 4 or (np.diff(fall_part) <= 8.0).mean() < 0.7:
        return None
    return {'drop': drop}


def analyze_note(ts, cs, note, prev, nxt):
    res = {'vib': None, 'scoop': None, 'fall': None, 'std': None}
    s, e = note['start'], note['end']
    m = (ts >= s - 0.3) & (ts <= e + 0.25)
    t, c = ts[m], cs[m]
    if len(t) < 5:
        return res
    mm = (t >= s + 0.15) & (t <= e - 0.05)
    if mm.sum() >= 5:
        cc = c[mm]
        res['std'] = float(np.median(np.abs(cc - np.median(cc))) * 1.4826)
    prev_ok = (prev is None) or (s - prev['end'] > 0.05) or (prev['midi'] >= note['midi'])
    next_gap = (nxt['start'] - e) if nxt is not None else 9.9
    res['fall'] = detect_fall(t, c, s, e, next_gap)
    vib_end = e - 0.02 - (FALL_SEC + 0.05 if res['fall'] else 0.0)
    res['vib'] = detect_vibrato(t, c, s + 0.15, vib_end)
    res['scoop'] = detect_scoop(t, c, s, prev_ok)
    return res


def score_with_v2(starts, ends, mids, ts, m_arr, valid, latency, shift):
    if len(starts) == 0 or len(ts) == 0:
        return 0.0
    gt = ts - latency
    idx = np.searchsorted(starts, gt, side='right') - 1
    idc = np.clip(idx, 0, len(starts) - 1)
    active = (idx >= 0) & (gt < ends[idc])
    elapsed = gt - starts[idc]
    diff = fold_diff(m_arr, mids[idc] + shift)
    a = np.abs(diff) * 100.0
    sc = np.clip(1.0 - (a - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS), 0.0, 1.0)
    sc = np.where(valid, sc, 0.0)
    count = active & ~((elapsed < ONSET_GRACE) & (sc == 0.0))
    k = int(count.sum())
    return 100.0 * float(sc[count].sum()) / k if k > 0 else 0.0


class NoteV2(BaseModel):
    midi: float
    time: float
    duration: float


class FrameV2(BaseModel):
    ts: float
    smooth: float | None
    raw: float | None


class ScoreV2Request(BaseModel):
    notes: list[NoteV2]
    frames: list[FrameV2]
    latency: float = 0.15
    key_transpose: int = 0


@app.post("/api/score-v2")
def evaluate_score_v2(req: ScoreV2Request):
    if len(req.notes) == 0 or len(req.frames) < 5:
        return {
            "base": 0.0, "bonus": 0.0, "total": 0.0, "rank": "D",
            "voiced": 0.0, "stab": 0.0, "expr": 0.0, "med": 0.0,
            "counts": {"vib": 0, "scoop": 0, "fall": 0},
            "bonuses": {"vib": 0.0, "scoop": 0.0, "fall": 0.0},
            "note_results": [], "fit": None
        }

    notes = []
    for n in req.notes:
        notes.append({
            "start": float(n.time),
            "end": float(n.time + n.duration),
            "midi": float(n.midi + req.key_transpose),
            "sum": 0.0,
            "cnt": 0,
            "tech": {},
            "std": None
        })

    starts = np.array([n["start"] for n in notes])
    ends = np.array([n["end"] for n in notes])
    mids = np.array([n["midi"] for n in notes])

    ts = np.array([f.ts for f in req.frames], dtype=float)
    valid = np.array([f.smooth is not None for f in req.frames], dtype=bool)
    m_arr = np.array([f.smooth if f.smooth is not None else 0.0 for f in req.frames], dtype=float)

    gt_arr = ts - req.latency
    total_sum = 0.0
    total_cnt = 0
    n_voiced = 0
    diffs = []

    for gt, sm, is_val in zip(gt_arr, m_arr, valid):
        idx = int(np.searchsorted(starts, gt, side='right')) - 1
        if 0 <= idx < len(notes) and gt < ends[idx]:
            n = notes[idx]
            elapsed = gt - n["start"]
            if not is_val:
                s = 0.0
            else:
                d = fold_diff(sm, n["midi"])
                ac = abs(d) * 100.0
                if ac <= FULL_SCORE_CENTS:
                    s = 1.0
                elif ac >= ZERO_SCORE_CENTS:
                    s = 0.0
                else:
                    s = 1.0 - (ac - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS)

            if not (elapsed < ONSET_GRACE and s == 0.0):
                n["sum"] += s
                n["cnt"] += 1
                total_sum += s
                total_cnt += 1
                if is_val:
                    n_voiced += 1
                    diffs.append(fold_diff(sm, n["midi"]) * 100.0)

    # 表現力解析（rawトレースを使用）
    raw_pts = [(f.ts - req.latency, f.raw) for f in req.frames if f.raw is not None]
    raw_ts = np.array([p[0] for p in raw_pts], dtype=float) if raw_pts else np.array([])
    raw_m = np.array([p[1] for p in raw_pts], dtype=float) if raw_pts else np.array([])

    bonus = {"vib": 0.0, "scoop": 0.0, "fall": 0.0}
    counts = {"vib": 0, "scoop": 0, "fall": 0}

    for i, n in enumerate(notes):
        if len(raw_ts) >= 5:
            sel = (raw_ts >= n["start"] - 0.35) & (raw_ts <= n["end"] + 0.3)
            if sel.sum() >= 5:
                t_sub = raw_ts[sel]
                c_sub = fold_diff(raw_m[sel], n["midi"]) * 100.0
                keep = np.abs(c_sub) <= 450.0
                t_sub, c_sub = t_sub[keep], c_sub[keep]
                if len(t_sub) >= 5:
                    prev_n = notes[i - 1] if i > 0 else None
                    next_n = notes[i + 1] if i + 1 < len(notes) else None
                    res = analyze_note(t_sub, c_sub, n, prev_n, next_n)
                    n["std"] = res["std"]
                    acc = n["sum"] / n["cnt"] if n["cnt"] > 0 else 0.0
                    if acc >= EXPR_MIN_ACC:
                        if res["vib"]:
                            bonus["vib"] = min(CAP_VIB, bonus["vib"] + BONUS_VIB * res["vib"]["quality"])
                            counts["vib"] += 1
                            n["tech"]["vib"] = True
                        if res["scoop"]:
                            bonus["scoop"] = min(CAP_SCOOP, bonus["scoop"] + BONUS_SCOOP)
                            counts["scoop"] += 1
                            n["tech"]["scoop"] = True
                        if res["fall"]:
                            bonus["fall"] = min(CAP_FALL, bonus["fall"] + BONUS_FALL)
                            counts["fall"] += 1
                            n["tech"]["fall"] = True

    base = 100.0 * total_sum / total_cnt if total_cnt > 0 else 0.0
    bonus_total = sum(bonus.values())
    total = min(100.0, base + bonus_total)
    vr = (n_voiced / total_cnt * 100.0) if total_cnt > 0 else 0.0

    stds = [n["std"] for n in notes if n["std"] is not None and not n["tech"].get("vib")]
    stab = max(0.0, min(1.0, 1.0 - (float(np.mean(stds)) - 10.0) / 30.0)) * 100.0 if stds else 0.0
    cap_all = CAP_VIB + CAP_SCOOP + CAP_FALL
    expr = 100.0 * bonus_total / cap_all
    med = float(np.median(diffs)) if diffs else 0.0

    # 最適キー・遅延の自動探索 (compute_fit)
    base_mids = np.array([n.midi for n in req.notes], dtype=float)
    cur_fit_score = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, req.latency, req.key_transpose)
    best = (cur_fit_score, req.latency, req.key_transpose)
    for shift in range(-6, 7):
        for lat in np.arange(0.0, 0.62, 0.02):
            sc = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, float(lat), shift)
            if sc > best[0] + 1e-9:
                best = (sc, float(lat), shift)

    fit_result = None
    if best[0] - cur_fit_score >= 3.0:
        fit_result = {
            "cur": round(cur_fit_score, 1),
            "score": round(best[0], 1),
            "latency": round(best[1], 2),
            "shift": int(best[2])
        }

    note_results = []
    for n in notes:
        acc = (n["sum"] / n["cnt"]) if n["cnt"] > 0 else 0.0
        note_results.append({
            "acc": round(acc, 3),
            "tech": n["tech"]
        })

    return {
        "base": round(base, 1),
        "bonus": round(bonus_total, 1),
        "total": round(total, 1),
        "rank": rank_of(total),
        "voiced": round(vr, 1),
        "stab": round(stab, 1),
        "expr": round(expr, 1),
        "med": round(med, 1),
        "counts": counts,
        "bonuses": {k: round(v, 1) for k, v in bonus.items()},
        "note_results": note_results,
        "fit": fit_result
    }


@app.get("/")
def read_index():
    index_path = os.path.join(BASE_DIR, "index.html")
    return FileResponse(index_path)


@app.get("/songs.json")
def get_songs_json():
    songs_path = os.path.join(BASE_DIR, "songs.json")
    if os.path.exists(songs_path):
        return FileResponse(songs_path)
    else:
        raise HTTPException(status_code=404, detail=f"songs.json not found at {songs_path}")


@app.post("/api/upload-file")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    saved_path = os.path.join(TEMP_DIR, f"{file_id}{ext}")

    with open(saved_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        duration, notes, processed_wav_path, bpm = process_audio_file(saved_path)
        filename = os.path.basename(processed_wav_path)
        return {
            "status": "success",
            "audio_url": f"/temp_audio/{filename}",
            "duration": duration,
            "bpm": bpm,
            "notes": notes
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析エラー: {str(e)}")


@app.post("/api/load-url")
def load_from_url(req: UrlRequest):
    url = req.url
    file_id = str(uuid.uuid4())

    try:
        if "youtube.com" in url or "youtu.be" in url:
            output_template = os.path.join(TEMP_DIR, f"{file_id}.%(ext)s")
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            ydl_opts = {
                'format': 'bestaudio/best',
                'outtmpl': output_template,
                'quiet': True,
                'no_warnings': True,
                'noplaylist': True,
                'ffmpeg_location': ffmpeg_exe,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                }],
                'http_headers': {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                }
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            audio_from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import librosa
import numpy as np
from scipy.signal import medfilt
import os
import requests
import uuid
import soundfile as sf
import yt_dlp
import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = os.path.join(BASE_DIR, "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)


class UrlRequest(BaseModel):
    url: str


# =====================================================
#  音源解析（既存機能）
# =====================================================
def convert_and_load_audio(file_path):
    sr = 22050
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    wav_path = os.path.splitext(file_path)[0] + "_converted.wav"
    sf.write(wav_path, y, sr)
    return y, sr, wav_path


def process_audio_file(file_path, manual_bpm=116.0):
    y, sr, wav_path = convert_and_load_audio(file_path)
    duration = float(len(y) / sr)
    hop_length = 512
    frame_time = hop_length / sr

    if manual_bpm and manual_bpm > 0:
        bpm = manual_bpm
    else:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if isinstance(tempo, (list, np.ndarray)) else float(tempo)
        if bpm <= 0:
            bpm = 120.0

    sixteenth_note_dur = 60.0 / (bpm * 4.0)
    eighth_note_dur = 60.0 / (bpm * 2.0)

    y_harmonic, _ = librosa.effects.hpss(y)
    rms_raw = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(y=y_harmonic, hop_length=hop_length)[0]
    rms_max = np.maximum(rms_raw, rms_harm)

    active_rms = rms_max[rms_max > 0]
    if len(active_rms) > 0:
        auto_rms_threshold = np.percentile(active_rms, 10) * 0.5
    else:
        auto_rms_threshold = np.mean(rms_max) * 0.05

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C6'),
        sr=sr,
        hop_length=hop_length,
        fill_na=0
    )

    midi_notes = librosa.hz_to_midi(f0)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    valid_probs = voiced_probs[voiced_probs > 0]
    median_prob = float(np.median(valid_probs)) if len(valid_probs) > 0 else 0.0
    auto_prob_threshold = max(0.05, min(0.20, median_prob * 0.4))

    cleaned = np.where((voiced_probs >= auto_prob_threshold) & (rms_max > auto_rms_threshold) & (midi_notes > 0), midi_notes, 0)
    cleaned = np.nan_to_num(cleaned, nan=0)

    filled_notes = np.copy(cleaned)
    max_gap_frames = max(2, int(eighth_note_dur / frame_time))

    gap_len = 0
    for i in range(len(cleaned)):
        if cleaned[i] == 0:
            gap_len += 1
        else:
            if 0 < gap_len <= max_gap_frames and (i - gap_len - 1) >= 0:
                prev_val = cleaned[i - gap_len - 1]
                next_val = cleaned[i]
                if prev_val > 0 and next_val > 0:
                    interp_vals = np.linspace(prev_val, next_val, gap_len + 2)[1:-1]
                    filled_notes[i - gap_len: i] = interp_vals
            gap_len = 0

    kernel_size = max(3, int(sixteenth_note_dur / frame_time))
    if kernel_size % 2 == 0:
        kernel_size += 1

    filtered = medfilt(filled_notes, kernel_size=kernel_size)
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.023

    notes_data = []
    current_bar = None

    for t, note in zip(times, filtered):
        if note > 0:
            rounded_midi = int(round(note))
            if current_bar is None:
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
            elif current_bar["midi"] == rounded_midi and (t - (current_bar["time"] + current_bar["duration"])) < (dt * 2.5):
                current_bar["duration"] = round(float(t + dt - current_bar["time"]), 3)
            else:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
        else:
            if current_bar is not None:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = None

    if current_bar is not None and current_bar["duration"] >= 0.08:
        notes_data.append(current_bar)

    return duration, notes_data, wav_path, round(bpm, 1)


# =====================================================
#  pitch_karaoke_v2.py 採点・表現力解析ロジック
# =====================================================
FULL_SCORE_CENTS = 25.0
ZERO_SCORE_CENTS = 100.0
ONSET_GRACE = 0.10

EXPR_MIN_ACC = 0.60
VIB_RATE = (4.5, 8.5)
VIB_MIN_DEPTH = 40.0
VIB_MAX_DEPTH = 400.0
VIB_MIN_SEC = 0.5
SCOOP_MIN_CENTS = 70.0
SCOOP_MAX_CENTS = 300.0
SCOOP_MAX_SEC = 0.4
FALL_MIN_CENTS = 100.0
FALL_MAX_CENTS = 600.0
FALL_SEC = 0.35
BONUS_VIB, CAP_VIB = 1.0, 5.0
BONUS_SCOOP, CAP_SCOOP = 0.5, 2.0
BONUS_FALL, CAP_FALL = 0.5, 2.0


def fold_diff(m, target):
    return ((m - target + 6.0) % 12.0) - 6.0


def rank_of(score):
    for th, r in [(90, "S"), (80, "A"), (70, "B"), (60, "C")]:
        if score >= th:
            return r
    return "D"


def to_uniform(ts, cs, t0, t1, dt=0.02, max_gap=0.12):
    grid = np.arange(t0, t1, dt)
    if len(ts) < 2 or len(grid) == 0:
        return grid, np.full(len(grid), np.nan)
    idx = np.searchsorted(ts, grid)
    i1 = np.clip(idx, 1, len(ts) - 1)
    i0 = i1 - 1
    gap = ts[i1] - ts[i0]
    w = (grid - ts[i0]) / np.maximum(gap, 1e-9)
    val = cs[i0] + (cs[i1] - cs[i0]) * w
    valid = (idx > 0) & (idx < len(ts)) & (gap <= max_gap) & (grid >= ts[0]) & (grid <= ts[-1])
    val = np.where(valid, val, np.nan)
    return grid, val


def detect_vibrato(ts, cs, t0, t1):
    grid, v = to_uniform(ts, cs, t0, t1)
    if len(grid) < int(VIB_MIN_SEC / 0.02):
        return None
    valid = ~np.isnan(v)
    if valid.mean() < 0.8 or valid.sum() < 10:
        return None
    v = np.interp(grid, grid[valid], v[valid])
    x = np.arange(len(v)) * 0.02
    r = v - np.polyval(np.polyfit(x, v, 2), x)
    r = r - r.mean()
    n = len(r)
    win = np.hanning(n)
    nfft = 1024
    F = np.abs(np.fft.rfft(r * win, nfft))
    freqs = np.fft.rfftfreq(nfft, 0.02)
    band = (freqs >= VIB_RATE[0]) & (freqs <= VIB_RATE[1])
    k = int(np.argmax(np.where(band, F, 0.0)))
    f0 = float(freqs[k])
    depth = 2.0 * (2.0 * F[k] / np.sum(win))
    pw = F ** 2
    tot = pw[(freqs >= 1.0) & (freqs <= 12.0)].sum() + 1e-9
    conc = float(pw[(freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)].sum() / tot)
    cycles = f0 * n * 0.02
    if not (VIB_MIN_DEPTH <= depth <= VIB_MAX_DEPTH and conc >= 0.4 and cycles >= 2.5):
        return None
    rate_s = 1.0 - min(abs(f0 - 6.2) / 2.3, 1.0)
    depth_s = 1.0 - min(abs(depth - 100.0) / 100.0, 1.0)
    quality = 0.4 + 0.6 * (0.5 * rate_s + 0.5 * depth_s)
    return {'rate': f0, 'depth': float(depth), 'conc': conc, 'quality': float(quality)}


def detect_scoop(ts, cs, note_start, prev_ok):
    if not prev_ok:
        return None
    sel = (ts >= note_start - 0.08) & (ts <= note_start + SCOOP_MAX_SEC + 0.1)
    t, c = ts[sel], cs[sel]
    if len(t) < 5:
        return None
    c0 = float(np.median(c[:3]))
    if not (-SCOOP_MAX_CENTS <= c0 <= -SCOOP_MIN_CENTS):
        return None
    inn = np.where(np.abs(c) <= 40.0)[0]
    if len(inn) == 0:
        return None
    j = int(inn[0])
    t_reach = float(t[j] - t[0])
    if not (0.06 <= t_reach <= SCOOP_MAX_SEC):
        return None
    if j < 2 or np.max(np.diff(t[:j + 1])) > 0.12:
        return None
    seg = c[:j + 1]
    if (np.diff(seg) >= -8.0).mean() < 0.7:
        return None
    if seg[-1] - seg[0] < SCOOP_MIN_CENTS * 0.8:
        return None
    return {'from': c0, 'sec': t_reach}


def detect_fall(ts, cs, note_start, note_end, next_gap):
    if note_end - note_start < 0.5 or next_gap < 0.10:
        return None
    sel = (ts >= note_end - 0.8) & (ts <= note_end + 0.12)
    t, c = ts[sel], cs[sel]
    if len(t) < 8:
        return None
    hold = c[(t >= note_end - 0.8) & (t <= note_end - FALL_SEC)]
    tail = c[t >= note_end - 0.12]
    if len(hold) < 3 or len(tail) < 2:
        return None
    hold_lv = float(np.median(hold))
    tail_lv = float(np.median(tail[-3:]))
    drop = hold_lv - tail_lv
    if abs(hold_lv) > 60.0 or not (FALL_MIN_CENTS <= drop <= FALL_MAX_CENTS):
        return None
    fall_part = c[t >= note_end - FALL_SEC]
    if len(fall_part) < 4 or (np.diff(fall_part) <= 8.0).mean() < 0.7:
        return None
    return {'drop': drop}


def analyze_note(ts, cs, note, prev, nxt):
    res = {'vib': None, 'scoop': None, 'fall': None, 'std': None}
    s, e = note['start'], note['end']
    m = (ts >= s - 0.3) & (ts <= e + 0.25)
    t, c = ts[m], cs[m]
    if len(t) < 5:
        return res
    mm = (t >= s + 0.15) & (t <= e - 0.05)
    if mm.sum() >= 5:
        cc = c[mm]
        res['std'] = float(np.median(np.abs(cc - np.median(cc))) * 1.4826)
    prev_ok = (prev is None) or (s - prev['end'] > 0.05) or (prev['midi'] >= note['midi'])
    next_gap = (nxt['start'] - e) if nxt is not None else 9.9
    res['fall'] = detect_fall(t, c, s, e, next_gap)
    vib_end = e - 0.02 - (FALL_SEC + 0.05 if res['fall'] else 0.0)
    res['vib'] = detect_vibrato(t, c, s + 0.15, vib_end)
    res['scoop'] = detect_scoop(t, c, s, prev_ok)
    return res


def score_with_v2(starts, ends, mids, ts, m_arr, valid, latency, shift):
    if len(starts) == 0 or len(ts) == 0:
        return 0.0
    gt = ts - latency
    idx = np.searchsorted(starts, gt, side='right') - 1
    idc = np.clip(idx, 0, len(starts) - 1)
    active = (idx >= 0) & (gt < ends[idc])
    elapsed = gt - starts[idc]
    diff = fold_diff(m_arr, mids[idc] + shift)
    a = np.abs(diff) * 100.0
    sc = np.clip(1.0 - (a - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS), 0.0, 1.0)
    sc = np.where(valid, sc, 0.0)
    count = active & ~((elapsed < ONSET_GRACE) & (sc == 0.0))
    k = int(count.sum())
    return 100.0 * float(sc[count].sum()) / k if k > 0 else 0.0


class NoteV2(BaseModel):
    midi: float
    time: float
    duration: float


class FrameV2(BaseModel):
    ts: float
    smooth: float | None
    raw: float | None


class ScoreV2Request(BaseModel):
    notes: list[NoteV2]
    frames: list[FrameV2]
    latency: float = 0.15
    key_transpose: int = 0


@app.post("/api/score-v2")
def evaluate_score_v2(req: ScoreV2Request):
    if len(req.notes) == 0 or len(req.frames) < 5:
        return {
            "base": 0.0, "bonus": 0.0, "total": 0.0, "rank": "D",
            "voiced": 0.0, "stab": 0.0, "expr": 0.0, "med": 0.0,
            "counts": {"vib": 0, "scoop": 0, "fall": 0},
            "bonuses": {"vib": 0.0, "scoop": 0.0, "fall": 0.0},
            "note_results": [], "fit": None
        }

    notes = []
    for n in req.notes:
        notes.append({
            "start": float(n.time),
            "end": float(n.time + n.duration),
            "midi": float(n.midi + req.key_transpose),
            "sum": 0.0,
            "cnt": 0,
            "tech": {},
            "std": None
        })

    starts = np.array([n["start"] for n in notes])
    ends = np.array([n["end"] for n in notes])
    mids = np.array([n["midi"] for n in notes])

    ts = np.array([f.ts for f in req.frames], dtype=float)
    valid = np.array([f.smooth is not None for f in req.frames], dtype=bool)
    m_arr = np.array([f.smooth if f.smooth is not None else 0.0 for f in req.frames], dtype=float)

    gt_arr = ts - req.latency
    total_sum = 0.0
    total_cnt = 0
    n_voiced = 0
    diffs = []

    for gt, sm, is_val in zip(gt_arr, m_arr, valid):
        idx = int(np.searchsorted(starts, gt, side='right')) - 1
        if 0 <= idx < len(notes) and gt < ends[idx]:
            n = notes[idx]
            elapsed = gt - n["start"]
            if not is_val:
                s = 0.0
            else:
                d = fold_diff(sm, n["midi"])
                ac = abs(d) * 100.0
                if ac <= FULL_SCORE_CENTS:
                    s = 1.0
                elif ac >= ZERO_SCORE_CENTS:
                    s = 0.0
                else:
                    s = 1.0 - (ac - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS)

            if not (elapsed < ONSET_GRACE and s == 0.0):
                n["sum"] += s
                n["cnt"] += 1
                total_sum += s
                total_cnt += 1
                if is_val:
                    n_voiced += 1
                    diffs.append(fold_diff(sm, n["midi"]) * 100.0)

    # 表現力解析（rawトレースを使用）
    raw_pts = [(f.ts - req.latency, f.raw) for f in req.frames if f.raw is not None]
    raw_ts = np.array([p[0] for p in raw_pts], dtype=float) if raw_pts else np.array([])
    raw_m = np.array([p[1] for p in raw_pts], dtype=float) if raw_pts else np.array([])

    bonus = {"vib": 0.0, "scoop": 0.0, "fall": 0.0}
    counts = {"vib": 0, "scoop": 0, "fall": 0}

    for i, n in enumerate(notes):
        if len(raw_ts) >= 5:
            sel = (raw_ts >= n["start"] - 0.35) & (raw_ts <= n["end"] + 0.3)
            if sel.sum() >= 5:
                t_sub = raw_ts[sel]
                c_sub = fold_diff(raw_m[sel], n["midi"]) * 100.0
                keep = np.abs(c_sub) <= 450.0
                t_sub, c_sub = t_sub[keep], c_sub[keep]
                if len(t_sub) >= 5:
                    prev_n = notes[i - 1] if i > 0 else None
                    next_n = notes[i + 1] if i + 1 < len(notes) else None
                    res = analyze_note(t_sub, c_sub, n, prev_n, next_n)
                    n["std"] = res["std"]
                    acc = n["sum"] / n["cnt"] if n["cnt"] > 0 else 0.0
                    if acc >= EXPR_MIN_ACC:
                        if res["vib"]:
                            bonus["vib"] = min(CAP_VIB, bonus["vib"] + BONUS_VIB * res["vib"]["quality"])
                            counts["vib"] += 1
                            n["tech"]["vib"] = True
                        if res["scoop"]:
                            bonus["scoop"] = min(CAP_SCOOP, bonus["scoop"] + BONUS_SCOOP)
                            counts["scoop"] += 1
                            n["tech"]["scoop"] = True
                        if res["fall"]:
                            bonus["fall"] = min(CAP_FALL, bonus["fall"] + BONUS_FALL)
                            counts["fall"] += 1
                            n["tech"]["fall"] = True

    base = 100.0 * total_sum / total_cnt if total_cnt > 0 else 0.0
    bonus_total = sum(bonus.values())
    total = min(100.0, base + bonus_total)
    vr = (n_voiced / total_cnt * 100.0) if total_cnt > 0 else 0.0

    stds = [n["std"] for n in notes if n["std"] is not None and not n["tech"].get("vib")]
    stab = max(0.0, min(1.0, 1.0 - (float(np.mean(stds)) - 10.0) / 30.0)) * 100.0 if stds else 0.0
    cap_all = CAP_VIB + CAP_SCOOP + CAP_FALL
    expr = 100.0 * bonus_total / cap_all
    med = float(np.median(diffs)) if diffs else 0.0

    # 最適キー・遅延の自動探索 (compute_fit)
    base_mids = np.array([n.midi for n in req.notes], dtype=float)
    cur_fit_score = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, req.latency, req.key_transpose)
    best = (cur_fit_score, req.latency, req.key_transpose)
    for shift in range(-6, 7):
        for lat in np.arange(0.0, 0.62, 0.02):
            sc = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, float(lat), shift)
            if sc > best[0] + 1e-9:
                best = (sc, float(lat), shift)

    fit_result = None
    if best[0] - cur_fit_score >= 3.0:
        fit_result = {
            "cur": round(cur_fit_score, 1),
            "score": round(best[0], 1),
            "latency": round(best[1], 2),
            "shift": int(best[2])
        }

    note_results = []
    for n in notes:
        acc = (n["sum"] / n["cnt"]) if n["cnt"] > 0 else 0.0
        note_results.append({
            "acc": round(acc, 3),
            "tech": n["tech"]
        })

    return {
        "base": round(base, 1),
        "bonus": round(bonus_total, 1),
        "total": round(total, 1),
        "rank": rank_of(total),
        "voiced": round(vr, 1),
        "stab": round(stab, 1),
        "expr": round(expr, 1),
        "med": round(med, 1),
        "counts": counts,
        "bonuses": {k: round(v, 1) for k, v in bonus.items()},
        "note_results": note_results,
        "fit": fit_result
    }


@app.get("/")
def read_index():
    index_path = os.path.join(BASE_DIR, "index.html")
    return FileResponse(index_path)


@app.get("/songs.json")
def get_songs_json():
    songs_path = os.path.join(BASE_DIR, "songs.json")
    if os.path.exists(songs_path):
        return FileResponse(songs_path)
    else:
        raise HTTPException(status_code=404, detail=f"songs.json not found at {songs_path}")


@app.post("/api/upload-file")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    saved_path = os.path.join(TEMP_DIR, f"{file_id}{ext}")

    with open(saved_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        duration, notes, processed_wav_path, bpm = process_audio_file(saved_path)
        filename = os.path.basename(processed_wav_path)
        return {
            "status": "success",
            "audio_url": f"/temp_audio/{filename}",
            "duration": duration,
            "bpm": bpm,
            "notes": notes
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析エラー: {str(e)}")


@app.post("/api/load-url")
def load_from_url(req: UrlRequest):
    url = req.url
    file_id = str(uuid.uuid4())

    try:
        if "youtube.com" in url or "youtu.be" in url:
            output_template = os.path.join(TEMP_DIR, f"{file_id}.%(ext)s")
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            ydl_opts = {
                'format': 'bestaudio/best',
                'outtmpl': output_template,
                'quiet': True,
                'no_warnings': True,
                'noplaylist': True,
                'ffmpeg_location': ffmpeg_exe,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                }],
                'http_headers': {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                }
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            audio_from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import librosa
import numpy as np
from scipy.signal import medfilt
import os
import requests
import uuid
import soundfile as sf
import yt_dlp
import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = os.path.join(BASE_DIR, "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)


class UrlRequest(BaseModel):
    url: str


# =====================================================
#  音源解析（既存機能）
# =====================================================
def convert_and_load_audio(file_path):
    sr = 22050
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    wav_path = os.path.splitext(file_path)[0] + "_converted.wav"
    sf.write(wav_path, y, sr)
    return y, sr, wav_path


def process_audio_file(file_path, manual_bpm=116.0):
    y, sr, wav_path = convert_and_load_audio(file_path)
    duration = float(len(y) / sr)
    hop_length = 512
    frame_time = hop_length / sr

    if manual_bpm and manual_bpm > 0:
        bpm = manual_bpm
    else:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if isinstance(tempo, (list, np.ndarray)) else float(tempo)
        if bpm <= 0:
            bpm = 120.0

    sixteenth_note_dur = 60.0 / (bpm * 4.0)
    eighth_note_dur = 60.0 / (bpm * 2.0)

    y_harmonic, _ = librosa.effects.hpss(y)
    rms_raw = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(y=y_harmonic, hop_length=hop_length)[0]
    rms_max = np.maximum(rms_raw, rms_harm)

    active_rms = rms_max[rms_max > 0]
    if len(active_rms) > 0:
        auto_rms_threshold = np.percentile(active_rms, 10) * 0.5
    else:
        auto_rms_threshold = np.mean(rms_max) * 0.05

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C6'),
        sr=sr,
        hop_length=hop_length,
        fill_na=0
    )

    midi_notes = librosa.hz_to_midi(f0)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    valid_probs = voiced_probs[voiced_probs > 0]
    median_prob = float(np.median(valid_probs)) if len(valid_probs) > 0 else 0.0
    auto_prob_threshold = max(0.05, min(0.20, median_prob * 0.4))

    cleaned = np.where((voiced_probs >= auto_prob_threshold) & (rms_max > auto_rms_threshold) & (midi_notes > 0), midi_notes, 0)
    cleaned = np.nan_to_num(cleaned, nan=0)

    filled_notes = np.copy(cleaned)
    max_gap_frames = max(2, int(eighth_note_dur / frame_time))

    gap_len = 0
    for i in range(len(cleaned)):
        if cleaned[i] == 0:
            gap_len += 1
        else:
            if 0 < gap_len <= max_gap_frames and (i - gap_len - 1) >= 0:
                prev_val = cleaned[i - gap_len - 1]
                next_val = cleaned[i]
                if prev_val > 0 and next_val > 0:
                    interp_vals = np.linspace(prev_val, next_val, gap_len + 2)[1:-1]
                    filled_notes[i - gap_len: i] = interp_vals
            gap_len = 0

    kernel_size = max(3, int(sixteenth_note_dur / frame_time))
    if kernel_size % 2 == 0:
        kernel_size += 1

    filtered = medfilt(filled_notes, kernel_size=kernel_size)
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.023

    notes_data = []
    current_bar = None

    for t, note in zip(times, filtered):
        if note > 0:
            rounded_midi = int(round(note))
            if current_bar is None:
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
            elif current_bar["midi"] == rounded_midi and (t - (current_bar["time"] + current_bar["duration"])) < (dt * 2.5):
                current_bar["duration"] = round(float(t + dt - current_bar["time"]), 3)
            else:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
        else:
            if current_bar is not None:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = None

    if current_bar is not None and current_bar["duration"] >= 0.08:
        notes_data.append(current_bar)

    return duration, notes_data, wav_path, round(bpm, 1)


# =====================================================
#  pitch_karaoke_v2.py 採点・表現力解析ロジック
# =====================================================
FULL_SCORE_CENTS = 25.0
ZERO_SCORE_CENTS = 100.0
ONSET_GRACE = 0.10

EXPR_MIN_ACC = 0.60
VIB_RATE = (4.5, 8.5)
VIB_MIN_DEPTH = 40.0
VIB_MAX_DEPTH = 400.0
VIB_MIN_SEC = 0.5
SCOOP_MIN_CENTS = 70.0
SCOOP_MAX_CENTS = 300.0
SCOOP_MAX_SEC = 0.4
FALL_MIN_CENTS = 100.0
FALL_MAX_CENTS = 600.0
FALL_SEC = 0.35
BONUS_VIB, CAP_VIB = 1.0, 5.0
BONUS_SCOOP, CAP_SCOOP = 0.5, 2.0
BONUS_FALL, CAP_FALL = 0.5, 2.0


def fold_diff(m, target):
    return ((m - target + 6.0) % 12.0) - 6.0


def rank_of(score):
    for th, r in [(90, "S"), (80, "A"), (70, "B"), (60, "C")]:
        if score >= th:
            return r
    return "D"


def to_uniform(ts, cs, t0, t1, dt=0.02, max_gap=0.12):
    grid = np.arange(t0, t1, dt)
    if len(ts) < 2 or len(grid) == 0:
        return grid, np.full(len(grid), np.nan)
    idx = np.searchsorted(ts, grid)
    i1 = np.clip(idx, 1, len(ts) - 1)
    i0 = i1 - 1
    gap = ts[i1] - ts[i0]
    w = (grid - ts[i0]) / np.maximum(gap, 1e-9)
    val = cs[i0] + (cs[i1] - cs[i0]) * w
    valid = (idx > 0) & (idx < len(ts)) & (gap <= max_gap) & (grid >= ts[0]) & (grid <= ts[-1])
    val = np.where(valid, val, np.nan)
    return grid, val


def detect_vibrato(ts, cs, t0, t1):
    grid, v = to_uniform(ts, cs, t0, t1)
    if len(grid) < int(VIB_MIN_SEC / 0.02):
        return None
    valid = ~np.isnan(v)
    if valid.mean() < 0.8 or valid.sum() < 10:
        return None
    v = np.interp(grid, grid[valid], v[valid])
    x = np.arange(len(v)) * 0.02
    r = v - np.polyval(np.polyfit(x, v, 2), x)
    r = r - r.mean()
    n = len(r)
    win = np.hanning(n)
    nfft = 1024
    F = np.abs(np.fft.rfft(r * win, nfft))
    freqs = np.fft.rfftfreq(nfft, 0.02)
    band = (freqs >= VIB_RATE[0]) & (freqs <= VIB_RATE[1])
    k = int(np.argmax(np.where(band, F, 0.0)))
    f0 = float(freqs[k])
    depth = 2.0 * (2.0 * F[k] / np.sum(win))
    pw = F ** 2
    tot = pw[(freqs >= 1.0) & (freqs <= 12.0)].sum() + 1e-9
    conc = float(pw[(freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)].sum() / tot)
    cycles = f0 * n * 0.02
    if not (VIB_MIN_DEPTH <= depth <= VIB_MAX_DEPTH and conc >= 0.4 and cycles >= 2.5):
        return None
    rate_s = 1.0 - min(abs(f0 - 6.2) / 2.3, 1.0)
    depth_s = 1.0 - min(abs(depth - 100.0) / 100.0, 1.0)
    quality = 0.4 + 0.6 * (0.5 * rate_s + 0.5 * depth_s)
    return {'rate': f0, 'depth': float(depth), 'conc': conc, 'quality': float(quality)}


def detect_scoop(ts, cs, note_start, prev_ok):
    if not prev_ok:
        return None
    sel = (ts >= note_start - 0.08) & (ts <= note_start + SCOOP_MAX_SEC + 0.1)
    t, c = ts[sel], cs[sel]
    if len(t) < 5:
        return None
    c0 = float(np.median(c[:3]))
    if not (-SCOOP_MAX_CENTS <= c0 <= -SCOOP_MIN_CENTS):
        return None
    inn = np.where(np.abs(c) <= 40.0)[0]
    if len(inn) == 0:
        return None
    j = int(inn[0])
    t_reach = float(t[j] - t[0])
    if not (0.06 <= t_reach <= SCOOP_MAX_SEC):
        return None
    if j < 2 or np.max(np.diff(t[:j + 1])) > 0.12:
        return None
    seg = c[:j + 1]
    if (np.diff(seg) >= -8.0).mean() < 0.7:
        return None
    if seg[-1] - seg[0] < SCOOP_MIN_CENTS * 0.8:
        return None
    return {'from': c0, 'sec': t_reach}


def detect_fall(ts, cs, note_start, note_end, next_gap):
    if note_end - note_start < 0.5 or next_gap < 0.10:
        return None
    sel = (ts >= note_end - 0.8) & (ts <= note_end + 0.12)
    t, c = ts[sel], cs[sel]
    if len(t) < 8:
        return None
    hold = c[(t >= note_end - 0.8) & (t <= note_end - FALL_SEC)]
    tail = c[t >= note_end - 0.12]
    if len(hold) < 3 or len(tail) < 2:
        return None
    hold_lv = float(np.median(hold))
    tail_lv = float(np.median(tail[-3:]))
    drop = hold_lv - tail_lv
    if abs(hold_lv) > 60.0 or not (FALL_MIN_CENTS <= drop <= FALL_MAX_CENTS):
        return None
    fall_part = c[t >= note_end - FALL_SEC]
    if len(fall_part) < 4 or (np.diff(fall_part) <= 8.0).mean() < 0.7:
        return None
    return {'drop': drop}


def analyze_note(ts, cs, note, prev, nxt):
    res = {'vib': None, 'scoop': None, 'fall': None, 'std': None}
    s, e = note['start'], note['end']
    m = (ts >= s - 0.3) & (ts <= e + 0.25)
    t, c = ts[m], cs[m]
    if len(t) < 5:
        return res
    mm = (t >= s + 0.15) & (t <= e - 0.05)
    if mm.sum() >= 5:
        cc = c[mm]
        res['std'] = float(np.median(np.abs(cc - np.median(cc))) * 1.4826)
    prev_ok = (prev is None) or (s - prev['end'] > 0.05) or (prev['midi'] >= note['midi'])
    next_gap = (nxt['start'] - e) if nxt is not None else 9.9
    res['fall'] = detect_fall(t, c, s, e, next_gap)
    vib_end = e - 0.02 - (FALL_SEC + 0.05 if res['fall'] else 0.0)
    res['vib'] = detect_vibrato(t, c, s + 0.15, vib_end)
    res['scoop'] = detect_scoop(t, c, s, prev_ok)
    return res


def score_with_v2(starts, ends, mids, ts, m_arr, valid, latency, shift):
    if len(starts) == 0 or len(ts) == 0:
        return 0.0
    gt = ts - latency
    idx = np.searchsorted(starts, gt, side='right') - 1
    idc = np.clip(idx, 0, len(starts) - 1)
    active = (idx >= 0) & (gt < ends[idc])
    elapsed = gt - starts[idc]
    diff = fold_diff(m_arr, mids[idc] + shift)
    a = np.abs(diff) * 100.0
    sc = np.clip(1.0 - (a - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS), 0.0, 1.0)
    sc = np.where(valid, sc, 0.0)
    count = active & ~((elapsed < ONSET_GRACE) & (sc == 0.0))
    k = int(count.sum())
    return 100.0 * float(sc[count].sum()) / k if k > 0 else 0.0


class NoteV2(BaseModel):
    midi: float
    time: float
    duration: float


class FrameV2(BaseModel):
    ts: float
    smooth: float | None
    raw: float | None


class ScoreV2Request(BaseModel):
    notes: list[NoteV2]
    frames: list[FrameV2]
    latency: float = 0.15
    key_transpose: int = 0


@app.post("/api/score-v2")
def evaluate_score_v2(req: ScoreV2Request):
    if len(req.notes) == 0 or len(req.frames) < 5:
        return {
            "base": 0.0, "bonus": 0.0, "total": 0.0, "rank": "D",
            "voiced": 0.0, "stab": 0.0, "expr": 0.0, "med": 0.0,
            "counts": {"vib": 0, "scoop": 0, "fall": 0},
            "bonuses": {"vib": 0.0, "scoop": 0.0, "fall": 0.0},
            "note_results": [], "fit": None
        }

    notes = []
    for n in req.notes:
        notes.append({
            "start": float(n.time),
            "end": float(n.time + n.duration),
            "midi": float(n.midi + req.key_transpose),
            "sum": 0.0,
            "cnt": 0,
            "tech": {},
            "std": None
        })

    starts = np.array([n["start"] for n in notes])
    ends = np.array([n["end"] for n in notes])
    mids = np.array([n["midi"] for n in notes])

    ts = np.array([f.ts for f in req.frames], dtype=float)
    valid = np.array([f.smooth is not None for f in req.frames], dtype=bool)
    m_arr = np.array([f.smooth if f.smooth is not None else 0.0 for f in req.frames], dtype=float)

    gt_arr = ts - req.latency
    total_sum = 0.0
    total_cnt = 0
    n_voiced = 0
    diffs = []

    for gt, sm, is_val in zip(gt_arr, m_arr, valid):
        idx = int(np.searchsorted(starts, gt, side='right')) - 1
        if 0 <= idx < len(notes) and gt < ends[idx]:
            n = notes[idx]
            elapsed = gt - n["start"]
            if not is_val:
                s = 0.0
            else:
                d = fold_diff(sm, n["midi"])
                ac = abs(d) * 100.0
                if ac <= FULL_SCORE_CENTS:
                    s = 1.0
                elif ac >= ZERO_SCORE_CENTS:
                    s = 0.0
                else:
                    s = 1.0 - (ac - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS)

            if not (elapsed < ONSET_GRACE and s == 0.0):
                n["sum"] += s
                n["cnt"] += 1
                total_sum += s
                total_cnt += 1
                if is_val:
                    n_voiced += 1
                    diffs.append(fold_diff(sm, n["midi"]) * 100.0)

    # 表現力解析（rawトレースを使用）
    raw_pts = [(f.ts - req.latency, f.raw) for f in req.frames if f.raw is not None]
    raw_ts = np.array([p[0] for p in raw_pts], dtype=float) if raw_pts else np.array([])
    raw_m = np.array([p[1] for p in raw_pts], dtype=float) if raw_pts else np.array([])

    bonus = {"vib": 0.0, "scoop": 0.0, "fall": 0.0}
    counts = {"vib": 0, "scoop": 0, "fall": 0}

    for i, n in enumerate(notes):
        if len(raw_ts) >= 5:
            sel = (raw_ts >= n["start"] - 0.35) & (raw_ts <= n["end"] + 0.3)
            if sel.sum() >= 5:
                t_sub = raw_ts[sel]
                c_sub = fold_diff(raw_m[sel], n["midi"]) * 100.0
                keep = np.abs(c_sub) <= 450.0
                t_sub, c_sub = t_sub[keep], c_sub[keep]
                if len(t_sub) >= 5:
                    prev_n = notes[i - 1] if i > 0 else None
                    next_n = notes[i + 1] if i + 1 < len(notes) else None
                    res = analyze_note(t_sub, c_sub, n, prev_n, next_n)
                    n["std"] = res["std"]
                    acc = n["sum"] / n["cnt"] if n["cnt"] > 0 else 0.0
                    if acc >= EXPR_MIN_ACC:
                        if res["vib"]:
                            bonus["vib"] = min(CAP_VIB, bonus["vib"] + BONUS_VIB * res["vib"]["quality"])
                            counts["vib"] += 1
                            n["tech"]["vib"] = True
                        if res["scoop"]:
                            bonus["scoop"] = min(CAP_SCOOP, bonus["scoop"] + BONUS_SCOOP)
                            counts["scoop"] += 1
                            n["tech"]["scoop"] = True
                        if res["fall"]:
                            bonus["fall"] = min(CAP_FALL, bonus["fall"] + BONUS_FALL)
                            counts["fall"] += 1
                            n["tech"]["fall"] = True

    base = 100.0 * total_sum / total_cnt if total_cnt > 0 else 0.0
    bonus_total = sum(bonus.values())
    total = min(100.0, base + bonus_total)
    vr = (n_voiced / total_cnt * 100.0) if total_cnt > 0 else 0.0

    stds = [n["std"] for n in notes if n["std"] is not None and not n["tech"].get("vib")]
    stab = max(0.0, min(1.0, 1.0 - (float(np.mean(stds)) - 10.0) / 30.0)) * 100.0 if stds else 0.0
    cap_all = CAP_VIB + CAP_SCOOP + CAP_FALL
    expr = 100.0 * bonus_total / cap_all
    med = float(np.median(diffs)) if diffs else 0.0

    # 最適キー・遅延の自動探索 (compute_fit)
    base_mids = np.array([n.midi for n in req.notes], dtype=float)
    cur_fit_score = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, req.latency, req.key_transpose)
    best = (cur_fit_score, req.latency, req.key_transpose)
    for shift in range(-6, 7):
        for lat in np.arange(0.0, 0.62, 0.02):
            sc = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, float(lat), shift)
            if sc > best[0] + 1e-9:
                best = (sc, float(lat), shift)

    fit_result = None
    if best[0] - cur_fit_score >= 3.0:
        fit_result = {
            "cur": round(cur_fit_score, 1),
            "score": round(best[0], 1),
            "latency": round(best[1], 2),
            "shift": int(best[2])
        }

    note_results = []
    for n in notes:
        acc = (n["sum"] / n["cnt"]) if n["cnt"] > 0 else 0.0
        note_results.append({
            "acc": round(acc, 3),
            "tech": n["tech"]
        })

    return {
        "base": round(base, 1),
        "bonus": round(bonus_total, 1),
        "total": round(total, 1),
        "rank": rank_of(total),
        "voiced": round(vr, 1),
        "stab": round(stab, 1),
        "expr": round(expr, 1),
        "med": round(med, 1),
        "counts": counts,
        "bonuses": {k: round(v, 1) for k, v in bonus.items()},
        "note_results": note_results,
        "fit": fit_result
    }


@app.get("/")
def read_index():
    index_path = os.path.join(BASE_DIR, "index.html")
    return FileResponse(index_path)


@app.get("/songs.json")
def get_songs_json():
    songs_path = os.path.join(BASE_DIR, "songs.json")
    if os.path.exists(songs_path):
        return FileResponse(songs_path)
    else:
        raise HTTPException(status_code=404, detail=f"songs.json not found at {songs_path}")


@app.post("/api/upload-file")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    saved_path = os.path.join(TEMP_DIR, f"{file_id}{ext}")

    with open(saved_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        duration, notes, processed_wav_path, bpm = process_audio_file(saved_path)
        filename = os.path.basename(processed_wav_path)
        return {
            "status": "success",
            "audio_url": f"/temp_audio/{filename}",
            "duration": duration,
            "bpm": bpm,
            "notes": notes
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析エラー: {str(e)}")


@app.post("/api/load-url")
def load_from_url(req: UrlRequest):
    url = req.url
    file_id = str(uuid.uuid4())

    try:
        if "youtube.com" in url or "youtu.be" in url:
            output_template = os.path.join(TEMP_DIR, f"{file_id}.%(ext)s")
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            ydl_opts = {
                'format': 'bestaudio/best',
                'outtmpl': output_template,
                'quiet': True,
                'no_warnings': True,
                'noplaylist': True,
                'ffmpeg_location': ffmpeg_exe,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                }],
                'http_headers': {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                }
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            audio_from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import librosa
import numpy as np
from scipy.signal import medfilt
import os
import requests
import uuid
import soundfile as sf
import yt_dlp
import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = os.path.join(BASE_DIR, "temp_audio")
os.makedirs(TEMP_DIR, exist_ok=True)


class UrlRequest(BaseModel):
    url: str


# =====================================================
#  音源解析（既存機能）
# =====================================================
def convert_and_load_audio(file_path):
    sr = 22050
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    wav_path = os.path.splitext(file_path)[0] + "_converted.wav"
    sf.write(wav_path, y, sr)
    return y, sr, wav_path


def process_audio_file(file_path, manual_bpm=116.0):
    y, sr, wav_path = convert_and_load_audio(file_path)
    duration = float(len(y) / sr)
    hop_length = 512
    frame_time = hop_length / sr

    if manual_bpm and manual_bpm > 0:
        bpm = manual_bpm
    else:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if isinstance(tempo, (list, np.ndarray)) else float(tempo)
        if bpm <= 0:
            bpm = 120.0

    sixteenth_note_dur = 60.0 / (bpm * 4.0)
    eighth_note_dur = 60.0 / (bpm * 2.0)

    y_harmonic, _ = librosa.effects.hpss(y)
    rms_raw = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(y=y_harmonic, hop_length=hop_length)[0]
    rms_max = np.maximum(rms_raw, rms_harm)

    active_rms = rms_max[rms_max > 0]
    if len(active_rms) > 0:
        auto_rms_threshold = np.percentile(active_rms, 10) * 0.5
    else:
        auto_rms_threshold = np.mean(rms_max) * 0.05

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C6'),
        sr=sr,
        hop_length=hop_length,
        fill_na=0
    )

    midi_notes = librosa.hz_to_midi(f0)
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    valid_probs = voiced_probs[voiced_probs > 0]
    median_prob = float(np.median(valid_probs)) if len(valid_probs) > 0 else 0.0
    auto_prob_threshold = max(0.05, min(0.20, median_prob * 0.4))

    cleaned = np.where((voiced_probs >= auto_prob_threshold) & (rms_max > auto_rms_threshold) & (midi_notes > 0), midi_notes, 0)
    cleaned = np.nan_to_num(cleaned, nan=0)

    filled_notes = np.copy(cleaned)
    max_gap_frames = max(2, int(eighth_note_dur / frame_time))

    gap_len = 0
    for i in range(len(cleaned)):
        if cleaned[i] == 0:
            gap_len += 1
        else:
            if 0 < gap_len <= max_gap_frames and (i - gap_len - 1) >= 0:
                prev_val = cleaned[i - gap_len - 1]
                next_val = cleaned[i]
                if prev_val > 0 and next_val > 0:
                    interp_vals = np.linspace(prev_val, next_val, gap_len + 2)[1:-1]
                    filled_notes[i - gap_len: i] = interp_vals
            gap_len = 0

    kernel_size = max(3, int(sixteenth_note_dur / frame_time))
    if kernel_size % 2 == 0:
        kernel_size += 1

    filtered = medfilt(filled_notes, kernel_size=kernel_size)
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.023

    notes_data = []
    current_bar = None

    for t, note in zip(times, filtered):
        if note > 0:
            rounded_midi = int(round(note))
            if current_bar is None:
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
            elif current_bar["midi"] == rounded_midi and (t - (current_bar["time"] + current_bar["duration"])) < (dt * 2.5):
                current_bar["duration"] = round(float(t + dt - current_bar["time"]), 3)
            else:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = {
                    "midi": rounded_midi,
                    "time": round(float(t), 3),
                    "duration": round(dt, 3)
                }
        else:
            if current_bar is not None:
                if current_bar["duration"] >= 0.08:
                    notes_data.append(current_bar)
                current_bar = None

    if current_bar is not None and current_bar["duration"] >= 0.08:
        notes_data.append(current_bar)

    return duration, notes_data, wav_path, round(bpm, 1)


# =====================================================
#  pitch_karaoke_v2.py 採点・表現力解析ロジック
# =====================================================
FULL_SCORE_CENTS = 25.0
ZERO_SCORE_CENTS = 100.0
ONSET_GRACE = 0.10

EXPR_MIN_ACC = 0.60
VIB_RATE = (4.5, 8.5)
VIB_MIN_DEPTH = 40.0
VIB_MAX_DEPTH = 400.0
VIB_MIN_SEC = 0.5
SCOOP_MIN_CENTS = 70.0
SCOOP_MAX_CENTS = 300.0
SCOOP_MAX_SEC = 0.4
FALL_MIN_CENTS = 100.0
FALL_MAX_CENTS = 600.0
FALL_SEC = 0.35
BONUS_VIB, CAP_VIB = 1.0, 5.0
BONUS_SCOOP, CAP_SCOOP = 0.5, 2.0
BONUS_FALL, CAP_FALL = 0.5, 2.0


def fold_diff(m, target):
    return ((m - target + 6.0) % 12.0) - 6.0


def rank_of(score):
    for th, r in [(90, "S"), (80, "A"), (70, "B"), (60, "C")]:
        if score >= th:
            return r
    return "D"


def to_uniform(ts, cs, t0, t1, dt=0.02, max_gap=0.12):
    grid = np.arange(t0, t1, dt)
    if len(ts) < 2 or len(grid) == 0:
        return grid, np.full(len(grid), np.nan)
    idx = np.searchsorted(ts, grid)
    i1 = np.clip(idx, 1, len(ts) - 1)
    i0 = i1 - 1
    gap = ts[i1] - ts[i0]
    w = (grid - ts[i0]) / np.maximum(gap, 1e-9)
    val = cs[i0] + (cs[i1] - cs[i0]) * w
    valid = (idx > 0) & (idx < len(ts)) & (gap <= max_gap) & (grid >= ts[0]) & (grid <= ts[-1])
    val = np.where(valid, val, np.nan)
    return grid, val


def detect_vibrato(ts, cs, t0, t1):
    grid, v = to_uniform(ts, cs, t0, t1)
    if len(grid) < int(VIB_MIN_SEC / 0.02):
        return None
    valid = ~np.isnan(v)
    if valid.mean() < 0.8 or valid.sum() < 10:
        return None
    v = np.interp(grid, grid[valid], v[valid])
    x = np.arange(len(v)) * 0.02
    r = v - np.polyval(np.polyfit(x, v, 2), x)
    r = r - r.mean()
    n = len(r)
    win = np.hanning(n)
    nfft = 1024
    F = np.abs(np.fft.rfft(r * win, nfft))
    freqs = np.fft.rfftfreq(nfft, 0.02)
    band = (freqs >= VIB_RATE[0]) & (freqs <= VIB_RATE[1])
    k = int(np.argmax(np.where(band, F, 0.0)))
    f0 = float(freqs[k])
    depth = 2.0 * (2.0 * F[k] / np.sum(win))
    pw = F ** 2
    tot = pw[(freqs >= 1.0) & (freqs <= 12.0)].sum() + 1e-9
    conc = float(pw[(freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)].sum() / tot)
    cycles = f0 * n * 0.02
    if not (VIB_MIN_DEPTH <= depth <= VIB_MAX_DEPTH and conc >= 0.4 and cycles >= 2.5):
        return None
    rate_s = 1.0 - min(abs(f0 - 6.2) / 2.3, 1.0)
    depth_s = 1.0 - min(abs(depth - 100.0) / 100.0, 1.0)
    quality = 0.4 + 0.6 * (0.5 * rate_s + 0.5 * depth_s)
    return {'rate': f0, 'depth': float(depth), 'conc': conc, 'quality': float(quality)}


def detect_scoop(ts, cs, note_start, prev_ok):
    if not prev_ok:
        return None
    sel = (ts >= note_start - 0.08) & (ts <= note_start + SCOOP_MAX_SEC + 0.1)
    t, c = ts[sel], cs[sel]
    if len(t) < 5:
        return None
    c0 = float(np.median(c[:3]))
    if not (-SCOOP_MAX_CENTS <= c0 <= -SCOOP_MIN_CENTS):
        return None
    inn = np.where(np.abs(c) <= 40.0)[0]
    if len(inn) == 0:
        return None
    j = int(inn[0])
    t_reach = float(t[j] - t[0])
    if not (0.06 <= t_reach <= SCOOP_MAX_SEC):
        return None
    if j < 2 or np.max(np.diff(t[:j + 1])) > 0.12:
        return None
    seg = c[:j + 1]
    if (np.diff(seg) >= -8.0).mean() < 0.7:
        return None
    if seg[-1] - seg[0] < SCOOP_MIN_CENTS * 0.8:
        return None
    return {'from': c0, 'sec': t_reach}


def detect_fall(ts, cs, note_start, note_end, next_gap):
    if note_end - note_start < 0.5 or next_gap < 0.10:
        return None
    sel = (ts >= note_end - 0.8) & (ts <= note_end + 0.12)
    t, c = ts[sel], cs[sel]
    if len(t) < 8:
        return None
    hold = c[(t >= note_end - 0.8) & (t <= note_end - FALL_SEC)]
    tail = c[t >= note_end - 0.12]
    if len(hold) < 3 or len(tail) < 2:
        return None
    hold_lv = float(np.median(hold))
    tail_lv = float(np.median(tail[-3:]))
    drop = hold_lv - tail_lv
    if abs(hold_lv) > 60.0 or not (FALL_MIN_CENTS <= drop <= FALL_MAX_CENTS):
        return None
    fall_part = c[t >= note_end - FALL_SEC]
    if len(fall_part) < 4 or (np.diff(fall_part) <= 8.0).mean() < 0.7:
        return None
    return {'drop': drop}


def analyze_note(ts, cs, note, prev, nxt):
    res = {'vib': None, 'scoop': None, 'fall': None, 'std': None}
    s, e = note['start'], note['end']
    m = (ts >= s - 0.3) & (ts <= e + 0.25)
    t, c = ts[m], cs[m]
    if len(t) < 5:
        return res
    mm = (t >= s + 0.15) & (t <= e - 0.05)
    if mm.sum() >= 5:
        cc = c[mm]
        res['std'] = float(np.median(np.abs(cc - np.median(cc))) * 1.4826)
    prev_ok = (prev is None) or (s - prev['end'] > 0.05) or (prev['midi'] >= note['midi'])
    next_gap = (nxt['start'] - e) if nxt is not None else 9.9
    res['fall'] = detect_fall(t, c, s, e, next_gap)
    vib_end = e - 0.02 - (FALL_SEC + 0.05 if res['fall'] else 0.0)
    res['vib'] = detect_vibrato(t, c, s + 0.15, vib_end)
    res['scoop'] = detect_scoop(t, c, s, prev_ok)
    return res


def score_with_v2(starts, ends, mids, ts, m_arr, valid, latency, shift):
    if len(starts) == 0 or len(ts) == 0:
        return 0.0
    gt = ts - latency
    idx = np.searchsorted(starts, gt, side='right') - 1
    idc = np.clip(idx, 0, len(starts) - 1)
    active = (idx >= 0) & (gt < ends[idc])
    elapsed = gt - starts[idc]
    diff = fold_diff(m_arr, mids[idc] + shift)
    a = np.abs(diff) * 100.0
    sc = np.clip(1.0 - (a - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS), 0.0, 1.0)
    sc = np.where(valid, sc, 0.0)
    count = active & ~((elapsed < ONSET_GRACE) & (sc == 0.0))
    k = int(count.sum())
    return 100.0 * float(sc[count].sum()) / k if k > 0 else 0.0


class NoteV2(BaseModel):
    midi: float
    time: float
    duration: float


class FrameV2(BaseModel):
    ts: float
    smooth: float | None
    raw: float | None


class ScoreV2Request(BaseModel):
    notes: list[NoteV2]
    frames: list[FrameV2]
    latency: float = 0.15
    key_transpose: int = 0


@app.post("/api/score-v2")
def evaluate_score_v2(req: ScoreV2Request):
    if len(req.notes) == 0 or len(req.frames) < 5:
        return {
            "base": 0.0, "bonus": 0.0, "total": 0.0, "rank": "D",
            "voiced": 0.0, "stab": 0.0, "expr": 0.0, "med": 0.0,
            "counts": {"vib": 0, "scoop": 0, "fall": 0},
            "bonuses": {"vib": 0.0, "scoop": 0.0, "fall": 0.0},
            "note_results": [], "fit": None
        }

    notes = []
    for n in req.notes:
        notes.append({
            "start": float(n.time),
            "end": float(n.time + n.duration),
            "midi": float(n.midi + req.key_transpose),
            "sum": 0.0,
            "cnt": 0,
            "tech": {},
            "std": None
        })

    starts = np.array([n["start"] for n in notes])
    ends = np.array([n["end"] for n in notes])
    mids = np.array([n["midi"] for n in notes])

    ts = np.array([f.ts for f in req.frames], dtype=float)
    valid = np.array([f.smooth is not None for f in req.frames], dtype=bool)
    m_arr = np.array([f.smooth if f.smooth is not None else 0.0 for f in req.frames], dtype=float)

    gt_arr = ts - req.latency
    total_sum = 0.0
    total_cnt = 0
    n_voiced = 0
    diffs = []

    for gt, sm, is_val in zip(gt_arr, m_arr, valid):
        idx = int(np.searchsorted(starts, gt, side='right')) - 1
        if 0 <= idx < len(notes) and gt < ends[idx]:
            n = notes[idx]
            elapsed = gt - n["start"]
            if not is_val:
                s = 0.0
            else:
                d = fold_diff(sm, n["midi"])
                ac = abs(d) * 100.0
                if ac <= FULL_SCORE_CENTS:
                    s = 1.0
                elif ac >= ZERO_SCORE_CENTS:
                    s = 0.0
                else:
                    s = 1.0 - (ac - FULL_SCORE_CENTS) / (ZERO_SCORE_CENTS - FULL_SCORE_CENTS)

            if not (elapsed < ONSET_GRACE and s == 0.0):
                n["sum"] += s
                n["cnt"] += 1
                total_sum += s
                total_cnt += 1
                if is_val:
                    n_voiced += 1
                    diffs.append(fold_diff(sm, n["midi"]) * 100.0)

    # 表現力解析（rawトレースを使用）
    raw_pts = [(f.ts - req.latency, f.raw) for f in req.frames if f.raw is not None]
    raw_ts = np.array([p[0] for p in raw_pts], dtype=float) if raw_pts else np.array([])
    raw_m = np.array([p[1] for p in raw_pts], dtype=float) if raw_pts else np.array([])

    bonus = {"vib": 0.0, "scoop": 0.0, "fall": 0.0}
    counts = {"vib": 0, "scoop": 0, "fall": 0}

    for i, n in enumerate(notes):
        if len(raw_ts) >= 5:
            sel = (raw_ts >= n["start"] - 0.35) & (raw_ts <= n["end"] + 0.3)
            if sel.sum() >= 5:
                t_sub = raw_ts[sel]
                c_sub = fold_diff(raw_m[sel], n["midi"]) * 100.0
                keep = np.abs(c_sub) <= 450.0
                t_sub, c_sub = t_sub[keep], c_sub[keep]
                if len(t_sub) >= 5:
                    prev_n = notes[i - 1] if i > 0 else None
                    next_n = notes[i + 1] if i + 1 < len(notes) else None
                    res = analyze_note(t_sub, c_sub, n, prev_n, next_n)
                    n["std"] = res["std"]
                    acc = n["sum"] / n["cnt"] if n["cnt"] > 0 else 0.0
                    if acc >= EXPR_MIN_ACC:
                        if res["vib"]:
                            bonus["vib"] = min(CAP_VIB, bonus["vib"] + BONUS_VIB * res["vib"]["quality"])
                            counts["vib"] += 1
                            n["tech"]["vib"] = True
                        if res["scoop"]:
                            bonus["scoop"] = min(CAP_SCOOP, bonus["scoop"] + BONUS_SCOOP)
                            counts["scoop"] += 1
                            n["tech"]["scoop"] = True
                        if res["fall"]:
                            bonus["fall"] = min(CAP_FALL, bonus["fall"] + BONUS_FALL)
                            counts["fall"] += 1
                            n["tech"]["fall"] = True

    base = 100.0 * total_sum / total_cnt if total_cnt > 0 else 0.0
    bonus_total = sum(bonus.values())
    total = min(100.0, base + bonus_total)
    vr = (n_voiced / total_cnt * 100.0) if total_cnt > 0 else 0.0

    stds = [n["std"] for n in notes if n["std"] is not None and not n["tech"].get("vib")]
    stab = max(0.0, min(1.0, 1.0 - (float(np.mean(stds)) - 10.0) / 30.0)) * 100.0 if stds else 0.0
    cap_all = CAP_VIB + CAP_SCOOP + CAP_FALL
    expr = 100.0 * bonus_total / cap_all
    med = float(np.median(diffs)) if diffs else 0.0

    # 最適キー・遅延の自動探索 (compute_fit)
    base_mids = np.array([n.midi for n in req.notes], dtype=float)
    cur_fit_score = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, req.latency, req.key_transpose)
    best = (cur_fit_score, req.latency, req.key_transpose)
    for shift in range(-6, 7):
        for lat in np.arange(0.0, 0.62, 0.02):
            sc = score_with_v2(starts, ends, base_mids, ts, m_arr, valid, float(lat), shift)
            if sc > best[0] + 1e-9:
                best = (sc, float(lat), shift)

    fit_result = None
    if best[0] - cur_fit_score >= 3.0:
        fit_result = {
            "cur": round(cur_fit_score, 1),
            "score": round(best[0], 1),
            "latency": round(best[1], 2),
            "shift": int(best[2])
        }

    note_results = []
    for n in notes:
        acc = (n["sum"] / n["cnt"]) if n["cnt"] > 0 else 0.0
        note_results.append({
            "acc": round(acc, 3),
            "tech": n["tech"]
        })

    return {
        "base": round(base, 1),
        "bonus": round(bonus_total, 1),
        "total": round(total, 1),
        "rank": rank_of(total),
        "voiced": round(vr, 1),
        "stab": round(stab, 1),
        "expr": round(expr, 1),
        "med": round(med, 1),
        "counts": counts,
        "bonuses": {k: round(v, 1) for k, v in bonus.items()},
        "note_results": note_results,
        "fit": fit_result
    }


@app.get("/")
def read_index():
    index_path = os.path.join(BASE_DIR, "index.html")
    return FileResponse(index_path)


@app.get("/songs.json")
def get_songs_json():
    songs_path = os.path.join(BASE_DIR, "songs.json")
    if os.path.exists(songs_path):
        return FileResponse(songs_path)
    else:
        raise HTTPException(status_code=404, detail=f"songs.json not found at {songs_path}")


@app.post("/api/upload-file")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    saved_path = os.path.join(TEMP_DIR, f"{file_id}{ext}")

    with open(saved_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        duration, notes, processed_wav_path, bpm = process_audio_file(saved_path)
        filename = os.path.basename(processed_wav_path)
        return {
            "status": "success",
            "audio_url": f"/temp_audio/{filename}",
            "duration": duration,
            "bpm": bpm,
            "notes": notes
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析エラー: {str(e)}")


@app.post("/api/load-url")
def load_from_url(req: UrlRequest):
    url = req.url
    file_id = str(uuid.uuid4())

    try:
        if "youtube.com" in url or "youtu.be" in url:
            output_template = os.path.join(TEMP_DIR, f"{file_id}.%(ext)s")
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            ydl_opts = {
                'format': 'bestaudio/best',
                'outtmpl': output_template,
                'quiet': True,
                'no_warnings': True,
                'noplaylist': True,
                'ffmpeg_location': ffmpeg_exe,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                }],
                'http_headers': {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                }
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            audio_path= os.path.join(TEMP_DIR, f"{file_id}.wav")
        else:
            response = requests.get(url, timeout=15)
            audio_path = os.path.join(TEMP_DIR, f"{file_id}.mp3")
            with open(audio_path, "wb") as f:
                f.write(response.content)

        duration, notes, processed_wav_path, bpm = process_audio_file(audio_path)
        filename = os.path.basename(processed_wav_path)
        return {
            "status": "success",
            "audio_url": f"/temp_audio/{filename}",
            "duration": duration,
            "bpm": bpm,
            "notes": notes
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"音源取得エラー: {str(e)}")


app.mount("/temp_audio", StaticFiles(directory=TEMP_DIR), name="temp_audio")
app.mount("/", StaticFiles(directory=BASE_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)