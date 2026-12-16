const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function freqToMidi(freq) {
    if (!freq || freq <= 0) return null;
    return Math.round(69 + 12 * Math.log2(freq / 440));
}

function freqToMidiFloat(freq) {
    if (!freq || freq <= 0 || !isFinite(freq)) return null;
    return 69 + 12 * Math.log2(freq / 440);
}

function midiToFreq(midi) {
    return 440 * Math.pow(2, (midi - 69) / 12);
}

function midiToNoteName(midi) {
    if (midi === null || midi === undefined) return '--';
    const m = Math.round(midi);
    const name = NOTE_NAMES[((m % 12) + 12) % 12];
    const octave = Math.floor(m / 12) - 1;
    return name + octave;
}

function getCentsOffset(sungFreq, targetFreq) {
    if (!sungFreq || !targetFreq) return 0;
    return Math.floor(1200 * Math.log2(sungFreq / targetFreq));
}

// =====================================================
//  pitch_karaoke_v2.py 設定パラメータ
// =====================================================
const PK_WINDOW = 0.09;            // 0.08 → 0.09 に少し広げて低い声の周期を確実に捉える
const PK_CLARITY_THRESHOLD = 0.42; // 鼻歌は倍音が少なく明瞭度が低めに出るため 0.42 に緩和
const PK_FMIN = 55;                // 80 → 55Hz に下げて、1〜2オクターブ下の低い鼻歌も拾う
const PK_FMAX = 850;
const PK_BAND_LO = 50;             // 70 → 50Hz に下げて低音域をカットしないようにする
const PK_BAND_HI = 1000;

const PK_CALIB_SEC = 1.0;
const PK_NOISE_MARGIN = 1.3;
const PK_MIN_VOL_THRESHOLD = 0.000015; // 鼻歌は声量が小さいため下限をさらに下げる
const PK_MAX_VOL_THRESHOLD = 0.015;
const PK_HYST = 0.40;
const PK_MIN_VOICED_FRAMES = 1;

const PK_MEDIAN_N = 9;
const PK_EMA_ALPHA = 0.18;
const PK_JUMP_SEMI = 4.0;
const PK_MAX_MISS = 20;

const PK_FULL_SCORE_CENTS = 40;
const PK_ZERO_SCORE_CENTS = 120;
const PK_ONSET_GRACE = 0.18;
const PK_DEFAULT_LATENCY = 0.15;

let songs = [];
let currentSong = null;

/* Global State */
let keyTranspose = 0;
let isPlaying = false;
let songTime = 0;
let lastTimestamp = 0;

let audioPlayer = new Audio();
let audioCtx = null;
let analyser = null;
let micStream = null;
let isMicActive = false;
let noiseGateThreshold = 0.005; // 自動キャリブレーションで更新される足切り音量

let synthOsc = null;
let guideGain = null;
let guideSoundEnabled = true;
let currentWaveform = 'piano';

let lastPlayedNoteId = null;
let activePianoNodes = [];

let currentSungFreq = 0;
let currentSungMidi = null;
let currentClarity = 0;

// pitch_karaoke_v2 状態変数
let pkLatency = PK_DEFAULT_LATENCY;
let pkRawQueue = [];
let pkSmoothMidi = null;
let pkRawMidi = null;
let pkMiss = 0;
let pkRun = 0;

let pkCalibrating = false;
let pkCalibVals = [];
let pkCalibUntil = 0;
let pkCalibWarn = false;

let pkTotalSum = 0.0;
let pkTotalCnt = 0;
let pkRecordedFrames = []; // { ts, smooth, raw }
let pkNoteStats = [];      // 各音符の { sum, cnt, tech }
let pkLastFit = null;

let userPitchBlocks = [];
let sparkleParticles = [];

let currentScore = 0;
let totalFramesEvaluated = 0;
let perfectHits = 0;
let goodHits = 0;

let techVibratoCount = 0;
let techLongToneCount = 0;
let techSlideUpCount = 0;
let techFallCount = 0;

// 簡易FFT用キャッシュ
let bandpassFilterCache = { n: 0, sr: 0, mask: null };

window.onload = async () => {
    if (window.location.protocol === 'file:') {
        const warn = document.getElementById('fileProtocolWarning');
        if (warn) warn.classList.remove('hidden');
    }

    setupKeyboardShortcuts();
    await loadSongsJson();
    initCanvas();
    requestAnimationFrame(gameLoop);
};

function setupKeyboardShortcuts() {
    window.addEventListener('keydown', (e) => {
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
        if (e.code === 'Space') {
            e.preventDefault();
            togglePlay();
        } else if (e.code === 'ArrowUp') {
            e.preventDefault();
            adjustLatency(0.02);
        } else if (e.code === 'ArrowDown') {
            e.preventDefault();
            adjustLatency(-0.02);
        } else if (e.key === 'n' || e.key === 'N') {
            startNoiseCalibration();
        } else if (e.key === 'g' || e.key === 'G') {
            toggleGuideSound();
        } else if (e.key === 'k' || e.key === 'K') {
            applyRecommendedFit();
        }
    });
}

function adjustLatency(delta) {
    pkLatency = Math.max(0.0, Math.min(0.6, +(pkLatency + delta).toFixed(2)));
    const el = document.getElementById('latencyDisplay');
    if (el) el.innerText = `遅延:${Math.round(pkLatency * 1000)}ms`;
}

function startNoiseCalibration() {
    if (!isMicActive) {
        showCustomToast("MIC OFF", "先にマイクをONにしてください。");
        return;
    }
    pkCalibrating = true;
    pkCalibWarn = false;
    pkCalibVals = [];
    pkCalibUntil = performance.now() + (0.3 + PK_CALIB_SEC) * 1000;
    showCustomToast("NOISE CALIBRATION", "ノイズ測定中… 1秒間静かにしてください");
}

function applyRecommendedFit() {
    if (!pkLastFit) return;
    keyTranspose = pkLastFit.shift;
    pkLatency = pkLastFit.latency;
    const keyDisplay = document.getElementById('keyDisplay');
    if (keyDisplay) keyDisplay.innerText = `KEY: ${keyTranspose > 0 ? '+' : ''}${keyTranspose}`;
    const latDisplay = document.getElementById('latencyDisplay');
    if (latDisplay) latDisplay.innerText = `遅延:${Math.round(pkLatency * 1000)}ms`;
    pkLastFit = null;
    closeScoreModal();
    stopSong();
    showCustomToast("APPLIED", `推奨設定（KEY: ${keyTranspose >= 0 ? '+' : ''}${keyTranspose} / 遅延: ${Math.round(pkLatency * 1000)}ms）を適用しました。`);
}

async function loadSongsJson() {
    try {
        const response = await fetch('/songs.json');
        if (response.ok) {
            songs = await response.json();
            populateSongSelect();
            if (songs.length > 0) {
                changeSong(0);
            }
        }
    } catch (error) {
        console.error("songs.json 取得エラー:", error);
    }
}

function populateSongSelect() {
    const select = document.getElementById('songSelect');
    if (!select) return;
    select.innerHTML = '';
    songs.forEach((s, idx) => {
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = `${s.title}`;
        select.appendChild(opt);
    });
}

function changeSong(index) {
    stopSong();
    currentSong = songs[index];
    const titleEl = document.getElementById('currentTrackTitle');
    if (titleEl && currentSong) titleEl.innerText = currentSong.title;
    else {
        audioPlayer.src = '';
    }
    const bpmSlider = document.getElementById('bpmSlider');
    if (bpmSlider) bpmSlider.value = currentSong.bpm || 120;
    const bpmDisplay = document.getElementById('bpmDisplay');
    if (bpmDisplay) bpmDisplay.innerText = currentSong.bpm || 120;
    resetNoteStats();
}

function resetNoteStats() {
    if (!currentSong || !currentSong.notes) {
        pkNoteStats = [];
        return;
    }
    pkNoteStats = currentSong.notes.map(() => ({ sum: 0.0, cnt: 0, tech: {} }));
}

function changeKey(delta) {
    keyTranspose = Math.max(-6, Math.min(6, keyTranspose + delta));
    const keyDisplay = document.getElementById('keyDisplay');
    if (keyDisplay) keyDisplay.innerText = `KEY: ${keyTranspose > 0 ? '+' : ''}${keyTranspose}`;
}

function updateBPM(val) {
    const bpmDisplay = document.getElementById('bpmDisplay');
    if (bpmDisplay) bpmDisplay.innerText = val;
    if (currentSong) currentSong.bpm = parseFloat(val);
}

function toggleGuideSound() {
    guideSoundEnabled = !guideSoundEnabled;
    const icon = document.getElementById('guideIcon');
    const txt = document.getElementById('guideText');
    if (guideSoundEnabled) {
        initAudio();
        if (icon) icon.className = 'fa-solid fa-volume-high text-neonCyan';
        if (txt) {
            txt.innerText = 'GUIDE';
            txt.className = 'text-neonCyan';
        }
    } else {
        if (icon) icon.className = 'fa-solid fa-volume-xmark text-slate-400';
        if (txt) {
            txt.innerText = 'MUTED';
            txt.className = 'text-slate-400';
        }
        if (guideGain) guideGain.gain.value = 0;
        stopWebAudioPiano(0.05);
        lastPlayedNoteId = null;
    }
}

function changeWaveform(wave) {
    currentWaveform = wave;
    if (wave !== 'piano' && synthOsc) {
        synthOsc.type = wave;
    }
    if (guideGain && audioCtx) guideGain.gain.setTargetAtTime(0, audioCtx.currentTime, 0.015);
    stopWebAudioPiano(0.05);
    lastPlayedNoteId = null;
}

function updateNoiseGate(val) {
    noiseGateThreshold = parseFloat(val);
    const gateVal = document.getElementById('noiseGateVal');
    if (gateVal) gateVal.innerText = noiseGateThreshold.toFixed(4);
}

function stopWebAudioPiano(fadeTime = 0.08) {
    if (!audioCtx || activePianoNodes.length === 0) return;
    const now = audioCtx.currentTime;
    activePianoNodes.forEach(({ osc, gain }) => {
        try {
            gain.gain.cancelScheduledValues(now);
            gain.gain.setValueAtTime(gain.gain.value, now);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + fadeTime);
            osc.stop(now + fadeTime + 0.02);
        } catch (e) {}
    });
    activePianoNodes = [];
}

function playWebAudioPiano(midiNote, duration) {
    if (!audioCtx) return;
    if (audioCtx.state === 'suspended') {
        audioCtx.resume();
    }
    stopWebAudioPiano(0.05);

    const now = audioCtx.currentTime;
    const freq = midiToFreq(midiNote);
    const noteDur = Math.max(0.15, duration);

    const partials = [
        { ratio: 1, type: 'triangle', amp: 0.32, decay: noteDur + 0.6 },
        { ratio: 2, type: 'sine',     amp: 0.14, decay: noteDur * 0.7 + 0.3 },
        { ratio: 3, type: 'sine',     amp: 0.06, decay: noteDur * 0.4 + 0.15 },
        { ratio: 4, type: 'sine',     amp: 0.025, decay: 0.12 }
    ];

    partials.forEach(p => {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();

        osc.type = p.type;
        osc.frequency.setValueAtTime(freq * p.ratio, now);

        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.linearRampToValueAtTime(p.amp, now + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + p.decay);

        osc.connect(gain);
        gain.connect(audioCtx.destination);

        osc.start(now);
        osc.stop(now + p.decay + 0.05);

        activePianoNodes.push({ osc, gain });
    });
}

/* Audio & Microphone Engine */
async function initAudio() {
    if (audioCtx) return;
    try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 4096;

        synthOsc = audioCtx.createOscillator();
        guideGain = audioCtx.createGain();
        synthOsc.type = currentWaveform === 'piano' ? 'sine' : currentWaveform;
        guideGain.gain.value = 0;
        synthOsc.connect(guideGain);
        guideGain.connect(audioCtx.destination);
        synthOsc.start();
    } catch (e) {
        console.error("AudioContext 初期化エラー:", e);
    }
}

async function toggleMicrophone() {
    await initAudio();
    if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
    }

    if (!isMicActive) {
        try {
            // 生の音声に近づけるためブラウザの自動ノイズ抑制・AGCをオフ
            micStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    echoCancellation: false,
                    noiseSuppression: false,
                    autoGainControl: false
                }
            });
            const micSource = audioCtx.createMediaStreamSource(micStream);
            micSource.connect(analyser);

            isMicActive = true;
            const micDot = document.getElementById('micDot');
            const micText = document.getElementById('micText');
            if (micDot) micDot.className = "w-2 h-2 rounded-full bg-neonGreen animate-pulse";
            if (micText) {
                micText.innerText = "MIC: ACTIVE";
                micText.className = "text-[10px] font-mono text-neonGreen";
            }

            // pitch_karaoke_v2 同様、起動直後に周囲ノイズ測定を実行
            startNoiseCalibration();
        } catch (err) {
            showCustomToast("MICROPHONE ERROR", "マイクへのアクセスに失敗しました: " + err.message);
        }
    } else {
        if (micStream) {
            micStream.getTracks().forEach(track => track.stop());
        }
        isMicActive = false;
        pkCalibrating = false;
        const micDot = document.getElementById('micDot');
        const micText = document.getElementById('micText');
        if (micDot) micDot.className = "w-2 h-2 rounded-full bg-red-500";
        if (micText) {
            micText.innerText = "MIC: OFF";
            micText.className = "text-[10px] font-mono text-slate-300";
        }
    }
}

// =====================================================
//  pitch_karaoke_v2.py 移植: バンドパス・ピッチ検出・スムージング
// =====================================================
function bandpassFFT(x, sr) {
    // 2のべき乗サイズにゼロパディングしてFFTバンドパス (70Hz〜1200Hz)
    let N = 1;
    while (N < x.length) N <<= 1;

    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < x.length; i++) re[i] = x[i];

    fftInPlace(re, im, false);

    const df = sr / N;
    for (let k = 0; k < N; k++) {
        const freq = k <= N / 2 ? k * df : (N - k) * df;
        if (freq < PK_BAND_LO || freq > PK_BAND_HI) {
            re[k] = 0;
            im[k] = 0;
        }
    }

    fftInPlace(re, im, true);
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = re[i];
    return out;
}

function fftInPlace(re, im, invert) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            [re[i], re[j]] = [re[j], re[i]];
            [im[i], im[j]] = [im[j], im[i]];
        }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const ang = (2 * Math.PI / len) * (invert ? -1 : 1);
        const wlenRe = Math.cos(ang);
        const wlenIm = Math.sin(ang);
        for (let i = 0; i < n; i += len) {
            let wRe = 1, wIm = 0;
            for (let j = 0; j < len / 2; j++) {
                const uRe = re[i + j], uIm = im[i + j];
                const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
                const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
                re[i + j] = uRe + vRe;
                im[i + j] = uIm + vIm;
                re[i + j + len / 2] = uRe - vRe;
                im[i + j + len / 2] = uIm - vIm;
                const nextWRe = wRe * wlenRe - wIm * wlenIm;
                wIm = wRe * wlenIm + wIm * wlenRe;
                wRe = nextWRe;
            }
        }
    }
    if (invert) {
        for (let i = 0; i < n; i++) {
            re[i] /= n;
            im[i] /= n;
        }
    }
}

function detectPitchV2(rawSignal, sr, volThr) {
    // DCオフセット除去 & バンドパス
    let mean = 0;
    for (let i = 0; i < rawSignal.length; i++) mean += rawSignal[i];
    mean /= rawSignal.length;

    const centered = new Float32Array(rawSignal.length);
    for (let i = 0; i < rawSignal.length; i++) centered[i] = rawSignal[i] - mean;

    const x = bandpassFFT(centered, sr);

    let sumSq = 0;
    for (let i = 0; i < x.length; i++) sumSq += x[i] * x[i];
    const rms = Math.sqrt(sumSq / x.length);

    if (rms < volThr) {
        return { freq: null, clarity: 0.0, rms };
    }

    const n = x.length;
    const lo = Math.floor(sr / PK_FMAX);
    const hi = Math.min(Math.floor(sr / PK_FMIN), n - 2);
    if (hi - lo < 3) {
        return { freq: null, clarity: 0.0, rms };
    }

    // FFT自己相関 (2*n ゼロパディング)
    let N = 1;
    while (N < 2 * n) N <<= 1;
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let i = 0; i < n; i++) re[i] = x[i];

    fftInPlace(re, im, false);
    for (let k = 0; k < N; k++) {
        const magSq = re[k] * re[k] + im[k] * im[k];
        re[k] = magSq;
        im[k] = 0;
    }
    fftInPlace(re, im, true);

    const r0 = re[0] + 1e-12;
    const corr = new Float64Array(n);
    for (let i = 0; i < n; i++) corr[i] = re[i] / r0;

    let maxv = -1;
    let maxIdx = lo;
    for (let lag = lo; lag < hi; lag++) {
        if (corr[lag] > maxv) {
            maxv = corr[lag];
            maxIdx = lag;
        }
    }

    if (maxv < PK_CLARITY_THRESHOLD) {
        return { freq: null, clarity: maxv, rms };
    }

    // 最初の有効ピーク探索 (thr = 0.9 * maxv)
    const thr = 0.9 * maxv;
    let idx = maxIdx;
    for (let lag = lo + 1; lag < hi - 1; lag++) {
        if (corr[lag] >= thr && corr[lag] >= corr[lag - 1] && corr[lag] >= corr[lag + 1]) {
            idx = lag;
            break;
        }
    }

    // 放物線補間
    const a = corr[idx - 1], b = corr[idx], c = corr[idx + 1];
    const denom = a - 2 * b + c;
    let shift = denom < 0 ? 0.5 * (a - c) / denom : 0.0;
    shift = Math.max(-0.5, Math.min(0.5, shift));
    const lag = idx + shift;
    const f = sr / lag;

    if (!isFinite(f) || f < PK_FMIN * 0.9 || f > PK_FMAX * 1.1) {
        return { freq: null, clarity: maxv, rms };
    }
    return { freq: f, clarity: maxv, rms };
}

// スムージング: [smoothMidi, rawMidi] を返す
function smoothPitchV2(f) {
    if (f === null || f <= 0 || !isFinite(f)) {
        pkMiss++;
        if (pkMiss <= PK_MAX_MISS && pkSmoothMidi !== null) {
            return [pkSmoothMidi, null];
        }
        pkRawQueue = [];
        pkSmoothMidi = null;
        pkRun = 0;
        return [null, null];
    }

    pkMiss = 0;
    pkRun++;
    const m = freqToMidiFloat(f);
    pkRawQueue.push(m);
    if (pkRawQueue.length > PK_MEDIAN_N) pkRawQueue.shift();

    if (pkSmoothMidi === null && pkRun < PK_MIN_VOICED_FRAMES) {
        return [null, null];
    }

    const sorted = [...pkRawQueue].sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)];

    if (pkSmoothMidi === null || Math.abs(med - pkSmoothMidi) > PK_JUMP_SEMI) {
        pkSmoothMidi = med;
    } else {
        pkSmoothMidi += PK_EMA_ALPHA * (med - pkSmoothMidi);
    }
    return [pkSmoothMidi, m];
}

function detectPitch() {
    if (!analyser || !isMicActive || !audioCtx) {
        return { freq: 0, clarity: 0, rms: 0, smooth: null, raw: null };
    }

    const sr = audioCtx.sampleRate;
    const winSamples = Math.min(analyser.fftSize, Math.floor(sr * PK_WINDOW));
    const fullBuf = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(fullBuf);
    const slice = fullBuf.slice(fullBuf.length - winSamples);

    const thr = pkCalibrating ? 1e9 : noiseGateThreshold * (pkSmoothMidi !== null ? PK_HYST : 1.0);
    const res = detectPitchV2(slice, sr, thr);

    if (pkCalibrating) {
        const now = performance.now();
        if (now >= pkCalibUntil - PK_CALIB_SEC * 1000) {
            pkCalibVals.push(res.rms);
        }
        if (now >= pkCalibUntil) {
            pkCalibVals.sort((a, b) => a - b);
            const floor = pkCalibVals.length > 0 ? pkCalibVals[Math.floor(pkCalibVals.length * 0.9)] : 0.0;
            const want = Math.max(PK_MIN_VOL_THRESHOLD, floor * PK_NOISE_MARGIN);
            pkCalibWarn = want > PK_MAX_VOL_THRESHOLD;
            noiseGateThreshold = Math.min(PK_MAX_VOL_THRESHOLD, want);

            const gateSlider = document.getElementById('noiseGateSlider');
            const gateVal = document.getElementById('noiseGateVal');
            if (gateSlider) gateSlider.value = noiseGateThreshold;
            if (gateVal) gateVal.innerText = noiseGateThreshold.toFixed(4);

            pkCalibrating = false;
            closeCustomToast();
            if (pkCalibWarn) {
                showCustomToast("CALIBRATION WARNING", "ノイズ測定中に大きな音が入りました。Nキーで測り直すと確実です。");
            }
        }
        pkSmoothMidi = null;
        pkRawMidi = null;
        return { freq: 0, clarity: 0, rms: res.rms, smooth: null, raw: null };
    }

    const [sm, raw] = smoothPitchV2(res.freq);
    pkSmoothMidi = sm;
    pkRawMidi = raw;

    return {
        freq: sm !== null ? midiToFreq(sm) : 0,
        clarity: res.clarity,
        rms: res.rms,
        smooth: sm,
        raw: raw
    };
}

function foldDiff(m, target) {
    return ((((m - target + 6.0) % 12.0) + 12.0) % 12.0) - 6.0;
}

function pkFrameScore(absCents) {
    if (absCents <= PK_FULL_SCORE_CENTS) return 1.0;
    if (absCents >= PK_ZERO_SCORE_CENTS) return 0.0;
    return 1.0 - (absCents - PK_FULL_SCORE_CENTS) / (PK_ZERO_SCORE_CENTS - PK_FULL_SCORE_CENTS);
}

/* API Integration (URL & File Loading) */
async function loadFromUrl() {
    const urlInput = document.getElementById('urlInput');
    const url = urlInput ? urlInput.value.trim() : '';
    if (!url) { showCustomToast("INPUT ERROR", "URLを入力してください。"); return; }

    const btn = document.getElementById('loadUrlBtn');
    if (btn) {
        btn.disabled = true;
        btn.innerText = "解析中...";
    }

    try {
        const res = await fetch('/api/load-url', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url })
        });
        const data = await res.json();
        if (data.status === 'success') {
            const newSong = {
                id: `url-${Date.now()}`,
                title: "YouTube / URL 音源",
                bpm: data.bpm,
                audio_url: data.audio_url,
                notes: data.notes
            };
            songs.push(newSong);
            populateSongSelect();
            const songSelect = document.getElementById('songSelect');
            if (songSelect) songSelect.value = songs.length - 1;
            changeSong(songs.length - 1);
            showCustomToast("SUCCESS", "音源の解析とガイドバーの作成が完了しました！");
        } else {
            showCustomToast("API ERROR", data.detail || "解析に失敗しました。");
        }
    } catch (e) {
        showCustomToast("SERVER ERROR", "サーバーとの通信に失敗しました。");
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerText = "URL解析";
        }
    }
}

async function handleAudioFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    showCustomToast("PROCESSING", "音源ファイルを解析中です。しばらくお待ちください...");

    try {
        const res = await fetch('/api/upload-file', { method: 'POST', body: formData });
        const data = await res.json();
        closeCustomToast();

        if (data.status === 'success') {
            const newSong = {
                id: `file-${Date.now()}`,
                title: file.name,
                bpm: data.bpm,
                audio_url: data.audio_url,
                notes: data.notes
            };
            songs.push(newSong);
            populateSongSelect();
            const songSelect = document.getElementById('songSelect');
            if (songSelect) songSelect.value = songs.length - 1;
            changeSong(songs.length - 1);
            showCustomToast("SUCCESS", "ファイルの解析が完了しました！");
        } else {
            showCustomToast("API ERROR", data.detail || "解析に失敗しました。");
        }
    } catch (e) {
        closeCustomToast();
        showCustomToast("SERVER ERROR", "通信エラーが発生しました。");
    }
}

/* Transport & Game Loop */
function togglePlay() {
    if (!isPlaying) {
        startSong();
    } else {
        pauseSong();
    }
}

async function startSong() {
    await initAudio();
    if (audioCtx && audioCtx.state === 'suspended') {
        await audioCtx.resume();
    }
    if (!isMicActive) {
        await toggleMicrophone();
    }
    lastPlayedNoteId = null;
    isPlaying = true;
    if (currentSong && currentSong.audio_url) {
        audioPlayer.play();
    }
    const playIcon = document.getElementById('playIcon');
    const playText = document.getElementById('playText');
    if (playIcon) playIcon.className = 'fa-solid fa-pause';
    if (playText) playText.innerText = 'PAUSE';
}

function pauseSong() {
    isPlaying = false;
    if (currentSong && currentSong.audio_url) {
        audioPlayer.pause();
    }
    const playIcon = document.getElementById('playIcon');
    const playText = document.getElementById('playText');
    if (playIcon) playIcon.className = 'fa-solid fa-play';
    if (playText) playText.innerText = 'RESUME';
    if (guideGain) guideGain.gain.value = 0;
    stopWebAudioPiano(0.05);
    lastPlayedNoteId = null;
}

function stopSong() {
    isPlaying = false;
    if (audioPlayer) {
        audioPlayer.pause();
        audioPlayer.currentTime = 0;
    }
    sparkleParticles = [];
    songTime = 0;
    userPitchBlocks = [];
    currentScore = 0;
    totalFramesEvaluated = 0;
    perfectHits = 0;
    goodHits = 0;
    techVibratoCount = 0;
    techLongToneCount = 0;
    techSlideUpCount = 0;
    techFallCount = 0;

    pkRawQueue = [];
    pkSmoothMidi = null;
    pkRawMidi = null;
    pkMiss = 0;
    pkRun = 0;
    pkTotalSum = 0.0;
    pkTotalCnt = 0;
    pkRecordedFrames = [];
    pkLastFit = null;
    resetNoteStats();

    const playIcon = document.getElementById('playIcon');
    const playText = document.getElementById('playText');
    if (playIcon) playIcon.className = 'fa-solid fa-play';
    if (playText) playText.innerText = 'START';
    if (guideGain) guideGain.gain.value = 0;
    stopWebAudioPiano(0.05);
    lastPlayedNoteId = null;

    updateHUD(null, 0, 0, 'READY', 0);
    updateTechniquesUI();
}

function gameLoop(timestamp) {
    if (!lastTimestamp) lastTimestamp = timestamp;
    const deltaTime = (timestamp - lastTimestamp) / 1000;
    lastTimestamp = timestamp;

    const pitchData = detectPitch();
    currentSungFreq = pitchData.freq;
    currentSungMidi = pitchData.smooth !== null ? Math.round(pitchData.smooth) : null;
    currentClarity = pitchData.clarity;

    if (isPlaying) {
        if (currentSong && currentSong.audio_url) {
            songTime = audioPlayer.currentTime;
        } else {
            songTime += deltaTime;
        }

        pkRecordedFrames.push({
            ts: songTime,
            smooth: pitchData.smooth,
            raw: pitchData.raw
        });

        evaluatePerformance();

        const maxTime = (currentSong && currentSong.notes && currentSong.notes.length > 0)
            ? currentSong.notes[currentSong.notes.length - 1].time + currentSong.notes[currentSong.notes.length - 1].duration + 0.8
            : 15;

        if (songTime >= maxTime) {
            pauseSong();
            showScoreModal();
        }
    }

    // 対数目盛の入力レベルメーター (pitch_karaoke_v2.py lvl関数準拠)
    const vuBar = document.getElementById('vuMeterBar');
    if (vuBar) {
        const lvl = Math.min(Math.max((Math.log10(Math.max(pitchData.rms, 1e-9)) + 5.0) / 5.0, 0.0), 1.0);
        vuBar.style.width = `${lvl * 100}%`;
    }

    if (isPlaying && pitchData.smooth !== null) {
        recordUserPitchBlock(songTime - pkLatency, pitchData.smooth, currentSungFreq);
    }

    renderPianoRoll();
    requestAnimationFrame(gameLoop);
}

function recordUserPitchBlock(time, smoothMidi, freq) {
    let displayMidi = smoothMidi;
    let snappedToGuide = false;

    // 1. オクターブ違い（-12, -24, +12など）を自動吸収し、お手本の青いバーへ吸着させる
    if (currentSong && currentSong.notes) {
        const nearNote = findNearestNote(time);
        if (nearNote) {
            const targetMidi = nearNote.note.midi + keyTranspose;
            // foldDiff により、何オクターブ下でも -6.0 〜 +6.0 半音の差に正規化される
            const diff = foldDiff(smoothMidi, targetMidi);

            if (Math.abs(diff) <= 0.70) {
                // ±70セント以内なら青いバーにピタッと重ねる（オク下でも完全に重なる）
                displayMidi = targetMidi;
                snappedToGuide = true;
            } else if (Math.abs(diff) <= 1.50) {
                // ±1.5半音以内なら青いバー側へ70%引き寄せる
                displayMidi = targetMidi + diff * 0.3;
                snappedToGuide = true;
            } else {
                displayMidi = targetMidi + diff;
            }
        }
    }

    const rounded = Math.round(displayMidi);

    // 2. 前のバーと繋げて1本の長い線にする
    if (userPitchBlocks.length > 0) {
        const lastBlock = userPitchBlocks[userPitchBlocks.length - 1];
        const gap = time - lastBlock.endTime;
        // オクターブを揃えた上で高さの差を計算
        const pitchDiff = Math.abs(foldDiff(displayMidi, lastBlock.midi));

        if (gap >= -0.05 && gap < 0.35 && pitchDiff < 1.5) {
            lastBlock.endTime = Math.max(lastBlock.endTime, time + 0.04);
            lastBlock.duration = lastBlock.endTime - lastBlock.startTime;
            const alignedMidi = lastBlock.midi + foldDiff(displayMidi, lastBlock.midi);
            lastBlock.midi = snappedToGuide
                ? (lastBlock.midi * 0.4 + alignedMidi * 0.6)
                : (lastBlock.midi * 0.8 + alignedMidi * 0.2);
            lastBlock.roundedMidi = Math.round(lastBlock.midi);
            return;
        }
    }

    userPitchBlocks.push({
        startTime: time,
        endTime: time + 0.10,
        duration: 0.10,
        midi: displayMidi,
        roundedMidi: rounded,
        freq: freq
    });

    if (userPitchBlocks.length > 600) {
        userPitchBlocks.shift();
    }
}
function findNearestNote(gt) {
    if (!currentSong || !currentSong.notes || currentSong.notes.length === 0) return null;
    let best = null;
    let bestIdx = -1;
    let bestD = 1e9;
    for (let i = 0; i < currentSong.notes.length; i++) {
        const n = currentSong.notes[i];
        if (gt >= n.time && gt < (n.time + n.duration)) {
            return { note: n, index: i, active: true };
        }
        const d = Math.min(Math.abs(gt - n.time), Math.abs(gt - (n.time + n.duration)));
        if (d < bestD) {
            bestD = d;
            best = n;
            bestIdx = i;
        }
    }
    return best ? { note: best, index: bestIdx, active: false } : null;
}

function evaluatePerformance() {
    if (!currentSong || !currentSong.notes) return;

    // 1. ガイド音再生（songTime基準）
    const guideNote = currentSong.notes.find(n =>
        songTime >= n.time && songTime <= (n.time + n.duration)
    );

    if (guideNote && guideSoundEnabled) {
        const targetMidi = guideNote.midi + keyTranspose;
        const targetFreq = midiToFreq(targetMidi);
        const noteUniqueId = `${guideNote.time}_${targetMidi}`;

        if (currentWaveform === 'piano') {
            if (guideGain && audioCtx) guideGain.gain.setTargetAtTime(0, audioCtx.currentTime, 0.015);
            if (lastPlayedNoteId !== noteUniqueId) {
                const remainDur = Math.max(0.15, (guideNote.time + guideNote.duration) - songTime);
                playWebAudioPiano(targetMidi, remainDur);
                lastPlayedNoteId = noteUniqueId;
            }
        } else if (guideGain && synthOsc) {
            synthOsc.frequency.setTargetAtTime(targetFreq, audioCtx.currentTime, 0.015);
            guideGain.gain.setTargetAtTime(0.18, audioCtx.currentTime, 0.015);
        }
    } else {
        if (guideGain && audioCtx) guideGain.gain.setTargetAtTime(0, audioCtx.currentTime, 0.015);
        if (lastPlayedNoteId !== null) {
            stopWebAudioPiano(0.08);
            lastPlayedNoteId = null;
        }
    }

    // 2. 採点評価（遅延補正後の gt = songTime - pkLatency 基準）
    const gt = songTime - pkLatency;
    const found = findNearestNote(gt);

    if (found && found.active) {
        const activeNote = found.note;
        const targetMidi = activeNote.midi + keyTranspose;
        const targetFreq = midiToFreq(targetMidi);
        const elapsed = gt - activeNote.time;

        let s = 0.0;
        let centsSigned = 0;

        if (pkSmoothMidi !== null) {
            const d = foldDiff(pkSmoothMidi, targetMidi);
            centsSigned = Math.round(d * 100);
            s = pkFrameScore(Math.abs(centsSigned));
        }

        // 音符の頭の猶予(ONSET_GRACE)以内かつ0点なら減点しない
        if (!(elapsed < PK_ONSET_GRACE && s === 0.0)) {
            if (pkNoteStats[found.index]) {
                pkNoteStats[found.index].sum += s;
                pkNoteStats[found.index].cnt += 1;
            }
            pkTotalSum += s;
            pkTotalCnt += 1;
            totalFramesEvaluated = pkTotalCnt;
            if (s >= 0.8) perfectHits++;
            else if (s >= 0.4) goodHits++;
        }

        const base100 = pkTotalCnt > 0 ? (100.0 * pkTotalSum / pkTotalCnt) : 0;
        currentScore = Math.round(base100 * 1000);

        let rating = 'MISS';
        if (pkSmoothMidi === null) rating = 'MISS';
        else if (Math.abs(centsSigned) <= PK_FULL_SCORE_CENTS) rating = 'PERFECT';
        else if (s > 0.0) rating = 'GOOD';

        updateHUD(targetMidi, targetFreq, pkSmoothMidi !== null ? midiToFreq(pkSmoothMidi) : 0, rating, centsSigned);
    } else {
        updateHUD(null, 0, pkSmoothMidi !== null ? midiToFreq(pkSmoothMidi) : 0, 'READY', 0);
    }
}

function updateHUD(targetMidi, targetFreq, sungFreq, rating, signedCents) {
    const targetNoteEl = document.getElementById('targetNote');
    const targetHzEl = document.getElementById('targetHz');
    const sungNoteEl = document.getElementById('sungNote');
    const sungHzEl = document.getElementById('sungHz');

    if (targetNoteEl) targetNoteEl.innerText = targetMidi !== null ? midiToNoteName(targetMidi) : '--';
    if (targetHzEl) targetHzEl.innerText = targetFreq ? `${Math.round(targetFreq)} Hz` : '0 Hz';

    if (sungNoteEl) sungNoteEl.innerText = pkSmoothMidi !== null ? midiToNoteName(pkSmoothMidi) : '--';
    if (sungHzEl) sungHzEl.innerText = sungFreq ? `${Math.round(sungFreq)} Hz` : '0 Hz';

    const badge = document.getElementById('ratingBadge');
    if (badge) {
        badge.innerText = rating;
        if (rating === 'PERFECT') {
            badge.className = "px-2 py-0.5 rounded text-[10px] font-black font-mono border border-neonGreen text-neonGreen bg-neonGreen/10 animate-bounce";
        } else if (rating === 'GOOD') {
            badge.className = "px-2 py-0.5 rounded text-[10px] font-black font-mono border border-neonYellow text-neonYellow bg-neonYellow/10";
        } else if (rating === 'MISS') {
            badge.className = "px-2 py-0.5 rounded text-[10px] font-black font-mono border border-neonRed text-neonRed bg-neonRed/10";
        } else {
            badge.className = "px-2 py-0.5 rounded text-[10px] font-black font-mono border border-slate-700 text-slate-500";
        }
    }

    const indicator = document.getElementById('centIndicator');
    const centText = document.getElementById('centText');
    if (indicator && centText) {
        if (pkSmoothMidi !== null && targetFreq > 0) {
            const clampedCents = Math.max(-50, Math.min(50, signedCents));
            const posPercent = 50 + (clampedCents / 50) * 45;
            indicator.style.left = `${posPercent}%`;
            centText.innerText = `${signedCents > 0 ? '+' : ''}${signedCents} Cent`;
        } else {
            indicator.style.left = `50%`;
            centText.innerText = `0 Cent`;
        }
    }

    const baseScore = pkTotalCnt > 0 ? (100.0 * pkTotalSum / pkTotalCnt) : 100.0;
    const accEl = document.getElementById('accuracyText');
    const liveScoreEl = document.getElementById('liveScore');
    if (accEl) accEl.innerText = `${baseScore.toFixed(1)}%`;
    if (liveScoreEl) liveScoreEl.innerText = String(currentScore).padStart(6, '0');
}

function updateTechniquesUI() {
    const v = document.getElementById('techVibrato');
    const l = document.getElementById('techLongTone');
    const s = document.getElementById('techSlideUp');
    const f = document.getElementById('techFall');
    if (v) v.innerText = techVibratoCount;
    if (l) l.innerText = techLongToneCount;
    if (s) s.innerText = techSlideUpCount;
    if (f) f.innerText = techFallCount;
}

/* Canvas Piano Roll Renderer */
let canvas, ctx;

function initCanvas() {
    canvas = document.getElementById('pianoRollCanvas');
    if (!canvas) return;
    ctx = canvas.getContext('2d');
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);
}

function resizeCanvas() {
    if (!canvas || !canvas.parentElement) return;
    canvas.width = canvas.parentElement.clientWidth;
    canvas.height = canvas.parentElement.clientHeight;
}

function spawnSparkles(x, y, count = 3) {
    for (let i = 0; i < count; i++) {
        const angle = Math.random() * Math.PI * 2;
        const speed = 15 + Math.random() * 45;
        sparkleParticles.push({
            x: x + (Math.random() - 0.5) * 6,
            y: y + (Math.random() - 0.5) * 10,
            vx: Math.cos(angle) * speed - 18, // 少し左へ流れる
            vy: Math.sin(angle) * speed - 10,
            size: 1.5 + Math.random() * 2.5,
            life: 1.0,
            decay: 0.025 + Math.random() * 0.03,
            isStar: Math.random() > 0.45
        });
    }
    if (sparkleParticles.length > 160) {
        sparkleParticles.splice(0, sparkleParticles.length - 160);
    }
}

function drawFourPointStar(ctx, cx, cy, outerR, innerR, color, alpha) {
    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
        const r = i % 2 === 0 ? outerR : innerR;
        const a = (i * Math.PI) / 4;
        const px = cx + Math.cos(a) * r;
        const py = cy + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
}

function renderPianoRoll() {
    if (!canvas || !ctx) return;

    const width = canvas.width;
    const height = canvas.height;

    // ミニマルダーク背景
    ctx.fillStyle = '#0b0e14';
    ctx.fillRect(0, 0, width, height);

    let minMidi = 55, maxMidi = 77;
    if (currentSong && currentSong.notes && currentSong.notes.length > 0) {
        const songMidis = currentSong.notes.map(n => n.midi + keyTranspose);
        minMidi = Math.min(...songMidis) - 3;
        maxMidi = Math.max(...songMidis) + 3;
    }

    const midiSpan = maxMidi - minMidi;
    const hitX = width * 0.25;
    const timeWindow = 5.0;
    const blockHeight = Math.max(11, Math.min(18, (height / midiSpan) * 0.75));
    const gtNow = songTime - pkLatency;
    const nowSec = performance.now() / 1000;

    // グリッド線＆音名ラベル
    for (let m = minMidi; m <= maxMidi; m++) {
        const y = height - ((m - minMidi) / midiSpan) * height;
        const isAccidental = [1, 3, 6, 8, 10].includes(m % 12);

        ctx.fillStyle = isAccidental ? 'rgba(19, 23, 34, 0.45)' : 'rgba(11, 14, 20, 0.2)';
        ctx.fillRect(0, y - (height / midiSpan), width, height / midiSpan);

        ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();

        if (m % 12 === 0 || m === minMidi) {
            ctx.fillStyle = '#475569';
            ctx.font = '10px monospace';
            ctx.fillText(midiToNoteName(m), 10, y - 3);
        }
    }

    // 1. ガイドバー描画（常に青のまま維持）
    if (currentSong && currentSong.notes) {
        currentSong.notes.forEach((note) => {
            const targetMidi = note.midi + keyTranspose;
            const noteStartX = hitX + ((note.time - songTime) / timeWindow) * (width - hitX);
            const noteWidth = Math.max(6, (note.duration / timeWindow) * (width - hitX));
            const noteY = height - ((targetMidi - minMidi) / midiSpan) * height;
            const barTop = noteY - blockHeight / 2;

            if (noteStartX + noteWidth <= 0 || noteStartX >= width) return;

            ctx.save();
            ctx.shadowColor = '#38bdf8';
            ctx.shadowBlur = 8;
            const baseGrad = ctx.createLinearGradient(noteStartX, 0, noteStartX + noteWidth, 0);
            baseGrad.addColorStop(0, '#38bdf8');
            baseGrad.addColorStop(1, '#0284c7');
            ctx.fillStyle = baseGrad;
            ctx.beginPath();
            ctx.roundRect(noteStartX, barTop, noteWidth, blockHeight, 4);
            ctx.fill();
            ctx.restore();

            ctx.fillStyle = '#090d16';
            ctx.font = 'bold 9px monospace';
            ctx.fillText(midiToNoteName(targetMidi), noteStartX + 4, noteY + 3);
        });
    }

// 2. ユーザーの歌声バー描画（重なった部分はピンクの光ごと完全に消し、黄色＋キラキラに置換）
    const userBarHeight = blockHeight * 0.72;
    userPitchBlocks.forEach((b) => {
        const blockStartX = hitX + ((b.startTime - gtNow) / timeWindow) * (width - hitX);
        const blockWidth = Math.max(6, (b.duration / timeWindow) * (width - hitX));
        const blockY = height - ((b.midi - minMidi) / midiSpan) * height;
        const barTop = blockY - userBarHeight / 2;

        if (blockStartX + blockWidth <= 0 || blockStartX >= width) return;

        // この歌声バーと重なっている青いガイドバーの区間を抽出
        const overlaps = [];
        if (currentSong && currentSong.notes) {
            for (let i = 0; i < currentSong.notes.length; i++) {
                const note = currentSong.notes[i];
                const targetMidi = note.midi + keyTranspose;
                const noteStart = note.time;
                const noteEnd = note.time + note.duration;

                if (b.endTime > noteStart && b.startTime < noteEnd) {
                    if (Math.abs(foldDiff(b.midi, targetMidi)) <= 0.75) {
                        const ovStart = Math.max(b.startTime, noteStart);
                        const ovEnd = Math.min(b.endTime, noteEnd);
                        if (ovEnd > ovStart) {
                            overlaps.push({ start: ovStart, end: ovEnd });
                        }
                    }
                }
            }
        }

        const bSpan = Math.max(0.001, b.endTime - b.startTime);

        // ベース：重なっていない部分だけピンク（本体＋ピンクの光）を描画
        ctx.save();
        if (overlaps.length > 0) {
            // 歌声バー全体から「重なった区間」をくり抜いたパスでクリッピング
            ctx.beginPath();
            ctx.rect(blockStartX - 20, barTop - 20, blockWidth + 40, userBarHeight + 40);
            overlaps.forEach((ov) => {
                const ovStartX = blockStartX + ((ov.start - b.startTime) / bSpan) * blockWidth;
                const ovW = Math.max(3, ((ov.end - ov.start) / bSpan) * blockWidth);
                // 反時計回り(true)で矩形を追加して穴を開ける
                ctx.rect(ovStartX + ovW, barTop - 20, -ovW, userBarHeight + 40);
            });
            ctx.clip();
        }

        ctx.shadowColor = '#f43f5e';
        ctx.shadowBlur = 10;
        const userGrad = ctx.createLinearGradient(blockStartX, 0, blockStartX + blockWidth, 0);
        userGrad.addColorStop(0, '#ff007f');
        userGrad.addColorStop(1, '#fb7185');
        ctx.fillStyle = userGrad;

        ctx.beginPath();
        ctx.roundRect(blockStartX, barTop, blockWidth, userBarHeight, 4);
        ctx.fill();
        ctx.restore();

        // 重なった部分だけ黄色（ゴールド）＋黄色の光＋キラキラを描画
        if (overlaps.length > 0) {
            overlaps.forEach((ov) => {
                const ovStartX = blockStartX + ((ov.start - b.startTime) / bSpan) * blockWidth;
                const ovW = Math.max(3, ((ov.end - ov.start) / bSpan) * blockWidth);

                // 外側にも黄色の光（シャドウ）を綺麗に出す
                ctx.save();
                ctx.shadowColor = '#facc15';
                ctx.shadowBlur = 14;
                const goldGrad = ctx.createLinearGradient(ovStartX, barTop, ovStartX, barTop + userBarHeight);
                goldGrad.addColorStop(0, '#fef08a');
                goldGrad.addColorStop(0.5, '#facc15');
                goldGrad.addColorStop(1, '#eab308');
                ctx.fillStyle = goldGrad;

                ctx.beginPath();
                ctx.roundRect(ovStartX, barTop, ovW, userBarHeight, 4);
                ctx.fill();
                ctx.restore();

                // 黄色に置き換わった区間の上でキラキラ星が瞬く
                const sparkleCount = Math.max(1, Math.floor(ovW / 20));
                for (let s = 0; s < sparkleCount; s++) {
                    const phase = (nowSec * 3.5 + s * 1.7 + ov.start * 5) % 1;
                    const sx = ovStartX + ((s + 0.5) / sparkleCount) * ovW;
                    const sy = blockY + Math.sin(nowSec * 6 + s * 2.3) * (userBarHeight * 0.25);
                    const starScale = Math.sin(phase * Math.PI);
                    if (starScale > 0.15) {
                        drawFourPointStar(ctx, sx, sy, 4.5 * starScale, 1.3 * starScale, '#ffffff', starScale);
                    }
                }
            });
        }
    });

    // 3. 判定ライン（プレイヘッド）
    ctx.save();
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur = 10;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(hitX, 0);
    ctx.lineTo(hitX, height);
    ctx.stroke();
    ctx.restore();

    // 4. 現在の歌声ヘッド＆ヒット時のキラキラパーティクル発生
    if (pkSmoothMidi !== null) {
        let dispMidi = pkSmoothMidi;
        let isHittingGuide = false;
        const near = findNearestNote(gtNow);

        if (near) {
            const tm = near.note.midi + keyTranspose;
            const diff = foldDiff(pkSmoothMidi, tm);
            dispMidi = tm + diff;
            if (near.active && Math.abs(diff) <= 0.75) {
                isHittingGuide = true;
            }
        }

        const sungY = height - ((dispMidi - minMidi) / midiSpan) * height;

        if (isPlaying && isHittingGuide) {
            spawnSparkles(hitX, sungY, 2);
            drawFourPointStar(ctx, hitX, sungY, 9, 2.5, '#fef08a', 0.95);
        }

        ctx.save();
        ctx.fillStyle = isHittingGuide ? '#fde047' : '#ff007f';
        ctx.shadowColor = isHittingGuide ? '#facc15' : '#ff007f';
        ctx.shadowBlur = 15;
        ctx.beginPath();
        ctx.arc(hitX, sungY, isHittingGuide ? 5.5 : 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    // 5. 飛び散るキラキラパーティクルの更新と描画
    for (let i = sparkleParticles.length - 1; i >= 0; i--) {
        const p = sparkleParticles[i];
        p.x += p.vx * 0.016;
        p.y += p.vy * 0.016;
        p.life -= p.decay;

        if (p.life <= 0) {
            sparkleParticles.splice(i, 1);
            continue;
        }

        if (p.isStar) {
            drawFourPointStar(ctx, p.x, p.y, p.size * 2.2 * p.life, p.size * 0.6 * p.life, '#fef08a', p.life);
        } else {
            ctx.save();
            ctx.globalAlpha = p.life;
            ctx.fillStyle = '#fde047';
            ctx.shadowColor = '#facc15';
            ctx.shadowBlur = 6;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.size * p.life, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
        }
    }
}
/* Modal Engine */
function openMidiModal() {
    const modal = document.getElementById('midiModal');
    if (modal) modal.classList.remove('hidden');
}

function closeMidiModal() {
    const modal = document.getElementById('midiModal');
    if (modal) modal.classList.add('hidden');
}

async function handleMidiUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    try {
        const arrayBuffer = await file.arrayBuffer();
        const midi = new Midi(arrayBuffer);

        let bestTrack = midi.tracks[0];
        midi.tracks.forEach(t => {
            if (t.notes.length > (bestTrack ? bestTrack.notes.length : 0)) {
                bestTrack = t;
            }
        });

        if (!bestTrack || bestTrack.notes.length === 0) {
            showCustomToast("MIDI ERROR", "MIDIファイルにノートデータが見つかりませんでした。");
            return;
        }

        const extractedNotes = bestTrack.notes.map(n => ({
            midi: n.midi,
            time: n.time,
            duration: n.duration
        }));

        const newSong = {
            id: `midi-${Date.now()}`,
            title: midi.header.name || file.name.replace('.mid', ''),
            artist: 'Imported MIDI Track',
            bpm: Math.round(midi.header.tempos[0]?.bpm || 120),
            audio_url: null,
            notes: extractedNotes
        };

        songs.push(newSong);
        populateSongSelect();
        const songSelect = document.getElementById('songSelect');
        if (songSelect) songSelect.value = songs.length - 1;
        changeSong(songs.length - 1);

        closeMidiModal();
        showCustomToast("MIDI SUCCESS", `"${newSong.title}" (${extractedNotes.length} 音符) をロードしました。`);
    } catch (err) {
        showCustomToast("MIDI ERROR", "MIDIファイルの読み込みに失敗しました: " + err.message);
    }
}

async function showScoreModal() {
    const modal = document.getElementById('scoreModal');
    if (!modal) return;
    modal.classList.remove('hidden');

    const resSongTitle = document.getElementById('resSongTitle');
    if (resSongTitle && currentSong) {
        resSongTitle.innerText = `${currentSong.title} - 高精度採点・表現力解析中...`;
    }

    try {
        const res = await fetch('/api/score-v2', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                notes: currentSong.notes.map(n => ({
                    midi: n.midi,
                    time: n.time,
                    duration: n.duration
                })),
                frames: pkRecordedFrames,
                latency: pkLatency,
                key_transpose: keyTranspose
            })
        });
        const data = await res.json();

        // テクニックカウントを反映
        techVibratoCount = data.counts.vib;
        techSlideUpCount = data.counts.scoop;
        techFallCount = data.counts.fall;
        updateTechniquesUI();

        if (resSongTitle && currentSong) {
            let titleText = `${currentSong.title} (平均ズレ ${data.med >= 0 ? '+' : ''}${data.med}c)`;
            if (data.fit) {
                pkLastFit = data.fit;
                titleText += ` | 推奨: KEY ${data.fit.shift >= 0 ? '+' : ''}${data.fit.shift}・遅延 ${Math.round(data.fit.latency * 1000)}ms なら ${data.fit.score}点 [Kキーで適用]`;
            }
            resSongTitle.innerText = titleText;
        }

        const resFinalScore = document.getElementById('resFinalScore');
        const resRankBadge = document.getElementById('resRankBadge');
        const resPitchAcc = document.getElementById('resPitchAcc');
        const resStability = document.getElementById('resStability');
        const resRhythm = document.getElementById('resRhythm');
        const resTechBonus = document.getElementById('resTechBonus');

        if (resFinalScore) resFinalScore.innerText = data.total.toFixed(1);
        if (resRankBadge) resRankBadge.innerText = data.rank;
        if (resPitchAcc) resPitchAcc.innerText = `${data.base.toFixed(1)}点`;
        if (resStability) resStability.innerText = `${data.stab.toFixed(0)}% (発声 ${data.voiced.toFixed(0)}%)`;
        if (resRhythm) resRhythm.innerText = `ビ${data.counts.vib} / し${data.counts.scoop} / フ${data.counts.fall}`;
        if (resTechBonus) resTechBonus.innerText = `+${data.bonus.toFixed(1)} 点`;

        renderRadarChart(data.base, data.voiced, data.stab, data.expr);
    } catch (e) {
        console.error("score-v2 APIエラー:", e);
        if (resSongTitle && currentSong) resSongTitle.innerText = currentSong.title;
    }
}

function closeScoreModal() {
    const modal = document.getElementById('scoreModal');
    if (modal) modal.classList.add('hidden');
}

function renderRadarChart(pitch, voiced, stability, expr) {
    const rCanvas = document.getElementById('radarCanvas');
    if (!rCanvas) return;
    const rCtx = rCanvas.getContext('2d');
    const W = rCanvas.width, H = rCanvas.height;
    const centerX = W / 2, centerY = H / 2, radius = 55;

    rCtx.clearRect(0, 0, W, H);

    const axes = [
        { label: '音程', value: Math.min(1, pitch / 100) },
        { label: '発声', value: Math.min(1, voiced / 100) },
        { label: '安定感', value: Math.min(1, stability / 100) },
        { label: '表現力', value: Math.min(1, expr / 100) }
    ];

    const angles = [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2];

    [0.25, 0.5, 0.75, 1.0].forEach(level => {
        rCtx.beginPath();
        for (let i = 0; i < 4; i++) {
            const x = centerX + Math.cos(angles[i] - Math.PI / 2) * radius * level;
            const y = centerY + Math.sin(angles[i] - Math.PI / 2) * radius * level;
            if (i === 0) rCtx.moveTo(x, y);
            else rCtx.lineTo(x, y);
        }
        rCtx.closePath();
        rCtx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
        rCtx.stroke();
    });

    for (let i = 0; i < 4; i++) {
        const x = centerX + Math.cos(angles[i] - Math.PI / 2) * radius;
        const y = centerY + Math.sin(angles[i] - Math.PI / 2) * radius;
        rCtx.beginPath();
        rCtx.moveTo(centerX, centerY);
        rCtx.lineTo(x, y);
        rCtx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
        rCtx.stroke();

        const lx = centerX + Math.cos(angles[i] - Math.PI / 2) * (radius + 14);
        const ly = centerY + Math.sin(angles[i] - Math.PI / 2) * (radius + 14);
        rCtx.fillStyle = '#00f0ff';
        rCtx.font = '9px monospace';
        rCtx.textAlign = 'center';
        rCtx.textBaseline = 'middle';
        rCtx.fillText(axes[i].label, lx, ly);
    }

    rCtx.beginPath();
    for (let i = 0; i < 4; i++) {
        const val = axes[i].value;
        const x = centerX + Math.cos(angles[i] - Math.PI / 2) * radius * val;
        const y = centerY + Math.sin(angles[i] - Math.PI / 2) * radius * val;
        if (i === 0) rCtx.moveTo(x, y);
        else rCtx.lineTo(x, y);
    }
    rCtx.closePath();
    rCtx.fillStyle = 'rgba(255, 0, 127, 0.4)';
    rCtx.fill();
    rCtx.strokeStyle = '#ff007f';
    rCtx.lineWidth = 2;
    rCtx.stroke();
}

function showCustomToast(title, message) {
    const toastTitle = document.getElementById('toastTitle');
    const toastMessage = document.getElementById('toastMessage');
    const toastModal = document.getElementById('customToastModal');
    if (toastTitle) toastTitle.innerText = title;
    if (toastMessage) toastMessage.innerText = message;
    if (toastModal) toastModal.classList.remove('hidden');
}

function closeCustomToast() {
    const toastModal = document.getElementById('customToastModal');
    if (toastModal) toastModal.classList.add('hidden');
}

window.retryGame = function() {
    closeScoreModal();
    stopSong();
    isPlaying = false;
    songTime = 0;
    lastTimestamp = 0;
};