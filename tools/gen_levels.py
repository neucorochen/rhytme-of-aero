#!/usr/bin/env python3
"""Генератор уровней для ритм-игры.
Запуск:  python3 tools/gen_levels.py   (из папки сайта)
Читает песни из SONGS ниже, анализирует аудио (librosa) и пишет levels.js.
Формат ноты: [время_мс, тип] или [время_мс, тип, длительность_мс] для длинной ноты.
Типы: 0,1,2 = клавиши (A,S,D); 3 = колёсико вверх; 4 = колёсико вниз.
Для каждой песни также режется кусочек-превью (лучший момент) в audio/preview/ — нужен ffmpeg.
"""
import json, os, subprocess, sys
import numpy as np, librosa
from scipy.signal import find_peaks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONGS = [
    dict(id="springy-bass-groove", title="Springy Bass Groove", artist="chilledlistening994",
         file="audio/springy-bass-groove.mp3", cover="covers/springy-bass-groove.jpg", color="#35e0c2"),
    dict(id="arcade-rush", title="Arcade Rush", artist="chilledlistening994",
         file="audio/arcade-rush.mp3", cover="covers/arcade-rush.jpg", color="#ff5fa2"),
    dict(id="games", title="Games", artist="2000s Pharrell Pop Type Beat",
         file="audio/games.mp3", cover="covers/games.jpg", color="#ffb347"),
    dict(id="biggest-loser", title="Biggest Loser", artist="Alt Rock / Indie Type Beat",
         file="audio/biggest-loser.mp3", cover="covers/biggest-loser.jpg", color="#7aa2ff"),
    dict(id="wassup", title="Wassup", artist="Fakemink / Earfzilla Type Beat",
         file="audio/wassup.mp3", cover="covers/wassup.jpg", color="#ff6a4d"),
    dict(id="sixxxxxx", title="Sixxxxxx", artist="Twentythree / 2013 Club Swag Type Beat",
         file="audio/sixxxxxx.mp3", cover="covers/sixxxxxx.jpg", color="#c26bff"),
    dict(id="fraud", title="Fraud", artist="Losercore x Indie Rock Type Beat",
         file="audio/fraud.mp3", cover="covers/fraud.jpg", color="#7dff9b"),
    dict(id="static", title="Static", artist="For Profit Swag / 2000s Type Beat",
         file="audio/static.mp3", cover="covers/static.jpg", color="#ffd24d"),
    dict(id="wonder", title="Wonder", artist="Tame Impala / Psychedelic Pop Type Beat",
         file="audio/wonder.mp3", cover="covers/wonder.jpg", color="#ff7ad9"),
]
# q_key/q_wheel: чем выше, тем меньше нот; gap_*: минимальный интервал в долях бита
DIFFS = {
    "easy":   dict(label="Лёгкий",   q_key=0.80, gap_key=1.90, q_wheel=0.90, gap_wheel=3.5, wheel_overlap=False, stars=1,
                   hold_min=0.70, hold_max=1.6, hold_gap=4.0, block_others=True,
                   whold_min=9.9, whold_max=0, whold_gap=99),
    "normal": dict(label="Обычный",  q_key=0.55, gap_key=0.95, q_wheel=0.75, gap_wheel=2.0, wheel_overlap=False, stars=2,
                   hold_min=0.55, hold_max=2.0, hold_gap=3.0, block_others=False,
                   whold_min=9.9, whold_max=0, whold_gap=99),
    "hard":   dict(label="Сложный",  q_key=0.35, gap_key=0.48, q_wheel=0.60, gap_wheel=1.0, wheel_overlap=True,  stars=3,
                   hold_min=0.40, hold_max=2.2, hold_gap=1.6, block_others=False,
                   whold_min=9.9, whold_max=0, whold_gap=99),
}
PREVIEW_LEN = 24.0
SR, HOP, NFFT = 22050, 256, 1024

def band_flux(S, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    L = np.log1p(30 * S[m])
    d = np.maximum(0, np.diff(L, axis=1, prepend=L[:, :1]))
    return d.sum(axis=0)

def norm(x):
    return x / (np.percentile(x, 97) + 1e-9)

def local_quantile_mask(vals, times, q, win=3.2):
    """True если значение >= q-квантиля в окне ±win секунд."""
    keep = np.zeros(len(vals), bool)
    for i, t in enumerate(times):
        m = np.abs(times - t) <= win
        keep[i] = vals[i] >= np.quantile(vals[m], q)
    return keep

def enforce_gap(idx, times, pri, gap):
    """Жадно оставляет самые приоритетные, соблюдая минимальный интервал."""
    chosen = []
    for i in sorted(idx, key=lambda k: -pri[k]):
        if all(abs(times[i] - times[j]) >= gap for j in chosen):
            chosen.append(i)
    return sorted(chosen)

def analyze(song):
    y, _ = librosa.load(os.path.join(ROOT, song["file"]), sr=SR, mono=True)
    dur = len(y) / SR
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    ft = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=HOP)
    low, mid, high = (norm(band_flux(S, freqs, a, b)) for a, b in ((30, 220), (220, 2200), (2200, 9000)))
    def level(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        v = np.log1p(30 * S[m]).mean(axis=0)
        v = np.convolve(v, np.hanning(7) / np.hanning(7).sum(), mode="same")
        return v / (np.percentile(v, 97) + 1e-9)
    lvl = [level(30, 220), level(220, 2200), level(2200, 9000)]
    lvl_mel = (lvl[1] + lvl[2]) / 2
    rms_f = librosa.feature.rms(S=S, frame_length=NFFT, hop_length=HOP)[0]
    rms_f = rms_f / (np.percentile(rms_f, 97) + 1e-9)
    comb = 1.0 * low + 0.9 * mid + 0.7 * high
    comb = np.convolve(comb, np.hanning(3) / np.hanning(3).sum(), mode="same")
    # темп и биты
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=512)
    tempo, bf = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=512, start_bpm=120, tightness=100)
    beats = librosa.frames_to_time(bf, sr=SR, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0])
    beat_len = 60.0 / bpm
    # огибающая громкости 10 Гц для визуалов
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=SR // 10)[0]
    env = np.clip(rms / (np.percentile(rms, 97) + 1e-9), 0, 1.2)
    # яркость (центроид) для направления колёсика
    cent = librosa.feature.spectral_centroid(S=S[(freqs >= 300) & (freqs < 6000)], freq=freqs[(freqs >= 300) & (freqs < 6000)])[0]
    # пики
    min_dist = int(0.075 / (HOP / SR))
    pk, _ = find_peaks(comb, distance=min_dist, height=0.18, prominence=0.10)
    times = ft[pk] - 0.008   # лёгкая поправка на задержку пика flux
    times = np.clip(times, 0, dur)
    # вес по положению в такте (оценка сильной доли)
    bi = np.searchsorted(beats, times)
    frac = np.zeros(len(times))
    for k, t in enumerate(times):
        i = int(np.clip(np.searchsorted(beats, t) - 1, 0, len(beats) - 2))
        frac[k] = (i, (t - beats[i]) / max(beats[i + 1] - beats[i], 1e-3))[1]
    near_beat = np.minimum(frac, 1 - frac) * beat_len           # секунд до ближайшей доли
    phase_w = np.where(near_beat < 0.03, 1.0, 0.55)
    # какая доля такта сильнее всего (по низким)
    bass_at_beat = np.array([low[min(np.searchsorted(ft, b), len(ft) - 1)] for b in beats])
    bar_phase = int(np.argmax([bass_at_beat[p::4].mean() for p in range(4)]))
    return dict(y=y, dur=dur, ft=ft, low=low, mid=mid, high=high, comb=comb, pk=pk, times=times,
                lvl=lvl, lvl_mel=lvl_mel, rms=rms_f, beats=beats, bpm=bpm, beat_len=beat_len, env=env, cent=cent, phase_w=phase_w, bar_phase=bar_phase)

def band_at(a, arr, t, w=0.04):
    i0, i1 = np.searchsorted(a["ft"], [t - w, t + w])
    return arr[i0:max(i1, i0 + 1)].max()

FPS = SR / HOP

def sustain(level, flux, t, max_s=2.6):
    """Как долго звук держится после удара в момент t (сек): пока уровень не упадёт или не начнётся новая атака."""
    i0 = int(t * FPS); i1 = min(len(level) - 1, i0 + int(max_s * FPS))
    if i0 >= len(level) - 2: return 0.0
    ref = level[i0:min(i1, i0 + int(0.12 * FPS) + 1)].max()
    if ref < 0.18: return 0.0
    for j in range(i0 + int(0.22 * FPS), i1):
        if level[j] < ref * 0.58 or flux[j] > 0.8:
            return (j - i0) / FPS
    return max_s

def add_key_holds(a, cfg, keys):
    """keys: [[ms, lane], ...] -> те же ноты, часть из которых стали длинными."""
    fluxes = [a["low"], a["mid"], a["high"]]
    out, lane_free, block_all, last_hold = [], [0.0, 0.0, 0.0], 0.0, -99.0
    for ms, lane in sorted(keys):
        t = ms / 1000
        if t < lane_free[lane] or t < block_all: continue
        d = sustain(a["lvl"][lane], fluxes[lane], t)
        if d >= cfg["hold_min"] and t - last_hold >= cfg["hold_gap"] * a["beat_len"]:
            d = round(min(d, cfg["hold_max"]), 2) - 0.05
            out.append([ms, lane, int(d * 1000)])
            lane_free[lane] = t + d + 0.18; last_hold = t + d
            if cfg["block_others"]: block_all = t + d + 0.1
        else:
            out.append([ms, lane])
    return out

def add_wheel_holds(a, cfg, wheel):
    out, free, last_hold = [], 0.0, -99.0
    for ms, typ in sorted(wheel):
        t = ms / 1000
        if t < free: continue
        d = sustain(a["lvl_mel"], (a["mid"] + a["high"]) / 2, t) if cfg["whold_max"] else 0
        if cfg["whold_max"] and d >= cfg["whold_min"] and t - last_hold >= cfg["whold_gap"] * a["beat_len"]:
            d = round(min(d, cfg["whold_max"]), 2) - 0.05
            out.append([ms, typ, int(d * 1000)]); free = t + d + 0.22; last_hold = t + d
        else:
            out.append([ms, typ])
    return out

def pick_preview(a):
    """Лучший момент: окно максимальной громкости, желательно начинающееся с «дропа», по границе такта."""
    rms, dur = a["rms"], a["dur"]
    n = len(rms); L = int(PREVIEW_LEN * FPS)
    best, best_s = -1, 0.0
    cands = [a["beats"][k] for k in range(len(a["beats"])) if (k % 4) == a["bar_phase"]]
    for s in cands:
        i = int(s * FPS)
        if s + PREVIEW_LEN > dur - 1.0 or s < 6.0 or i + L > n: continue
        e = rms[i:i + L].mean()
        pre = rms[max(0, i - int(4 * FPS)):i].mean() if i > int(2 * FPS) else e
        jump = max(0.0, rms[i:i + int(4 * FPS)].mean() - pre)
        score = e + 0.8 * jump - (0.12 if s < 8 else 0)
        if score > best: best, best_s = score, float(s)
    return best_s

def cut_preview(song, start):
    out = os.path.join(ROOT, "audio", "preview", song["id"] + ".mp3")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and not os.environ.get("REGEN_PREVIEW"):
        return "audio/preview/" + song["id"] + ".mp3"
    fade = f"afade=t=in:st=0:d=0.5,afade=t=out:st={PREVIEW_LEN - 1.6}:d=1.6"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{PREVIEW_LEN}",
                        "-i", os.path.join(ROOT, song["file"]), "-vn", "-af", fade, "-ac", "2", "-b:a", "112k", out], check=True)
        return "audio/preview/" + song["id"] + ".mp3"
    except Exception as e:
        print("  ! превью не создано (нужен ffmpeg):", e, file=sys.stderr)
        return None

def make_chart(a, cfg):
    times, pk = a["times"], a["pk"]
    strength = a["comb"][pk]
    pri = strength * (0.55 + 0.45 * a["phase_w"])
    # --- колёсико (выбираем первым) ---
    melodic = (a["mid"][pk] + a["high"][pk]) * (1.0 - 0.5 * np.clip(a["low"][pk], 0, 1))
    wpri = melodic * (0.6 + 0.4 * a["phase_w"])
    wok = local_quantile_mask(wpri, times, cfg["q_wheel"], win=4.0) & (strength > 0.3)
    w_idx = enforce_gap(list(np.where(wok)[0]), times, wpri, cfg["gap_wheel"] * a["beat_len"])
    wheel_times = times[w_idx]
    # --- клавиши ---
    ok = local_quantile_mask(pri, times, cfg["q_key"]) & (strength > 0.25)
    cand = list(np.where(ok)[0])
    if not cfg["wheel_overlap"] and len(wheel_times):
        cand = [i for i in cand if np.abs(wheel_times - times[i]).min() > 0.10]
    key_idx = enforce_gap(cand, times, pri, cfg["gap_key"] * a["beat_len"])
    notes, last = [], []
    for i in key_idx:
        t = times[i]
        v = np.array([band_at(a, a["low"], t), band_at(a, a["mid"], t), band_at(a, a["high"], t)])
        v = v * np.array([1.0, 1.05, 1.1])
        order = list(np.argsort(-v))
        lane = order[0]
        if len(last) >= 2 and last[-1] == last[-2] == lane:
            lane = order[1]
        last.append(int(lane))
        notes.append([int(round(t * 1000)), int(lane)])
    notes = add_key_holds(a, cfg, notes)
    # направление колёсика по изменению яркости звука
    prev_c, prev_dir, run = None, 3, 0
    wnotes = []
    for i in w_idx:
        c = a["cent"][min(pk[i], len(a["cent"]) - 1)]
        if prev_c is None:
            d = 3
        elif c > prev_c * 1.04:
            d = 3
        elif c < prev_c * 0.96:
            d = 4
        else:
            d = 7 - prev_dir
        run = run + 1 if d == prev_dir else 1
        if run > 3:
            d = 7 - d; run = 1
        prev_c, prev_dir = c, d
        wnotes.append([int(round(times[i] * 1000)), d])
    notes += add_wheel_holds(a, cfg, wnotes)
    notes.sort(key=lambda n: n[0])
    return notes

def main():
    out = []
    for s in SONGS:
        print("анализ:", s["title"], file=sys.stderr)
        a = analyze(s)
        charts = {}
        for k, cfg in DIFFS.items():
            charts[k] = make_chart(a, cfg)
            nk = sum(1 for n in charts[k] if n[1] < 3); nw = len(charts[k]) - nk
            hk = sum(1 for n in charts[k] if len(n) > 2 and n[1] < 3); hw = sum(1 for n in charts[k] if len(n) > 2 and n[1] >= 3)
            print(f"  {k:7s} keys={nk:4d} wheel={nw:3d} holds: keys={hk:2d} wheel={hw:2d}  ({len(charts[k])/a['dur']:.2f} нот/с)", file=sys.stderr)
        pst = pick_preview(a); prev = cut_preview(s, pst)
        print(f"  превью: с {pst:.1f} с", file=sys.stderr)
        out.append(dict(id=s["id"], title=s["title"], artist=s["artist"], file=s["file"], cover=s["cover"],
                        color=s["color"], preview=prev, pstart=round(pst, 1), bpm=round(a["bpm"], 1), duration=round(a["dur"], 2),
                        beats=[int(round(b * 1000)) for b in a["beats"]],
                        env=[int(round(float(v) * 100)) for v in a["env"]],
                        charts=charts))
    meta = {k: dict(label=v["label"], stars=v["stars"]) for k, v in DIFFS.items()}
    with open(os.path.join(ROOT, "levels.js"), "w", encoding="utf-8") as f:
        f.write("// Сгенерировано tools/gen_levels.py — не правьте вручную, лучше перегенерируйте.\n")
        f.write("window.DIFFS = " + json.dumps(meta, ensure_ascii=False) + ";\n")
        f.write("window.SONGS = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("levels.js записан", file=sys.stderr)

if __name__ == "__main__":
    main()
