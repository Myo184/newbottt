# ============================================================
#  Myanmar SRT → MP3 Studio  (Google Colab · single file)
#  Edge (Thiha/Nilar) + Gemini 3.8 voices · Gradio UI · Cloudflare link
#  + Band-limited speech removal (orig − vocals in speech band only)
#  + Speech-activity mask · crossfade · Demucs model choice
#  + Sync: tight trim · offset · borrow gap · MP3 Download button
# ============================================================
import subprocess, sys, os, re, time, shutil, tempfile, threading, asyncio, html, glob, base64
from pathlib import Path

def sh(c): subprocess.run(c, shell=True, check=False)

print("📦 Installing packages ...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "edge-tts", "gradio", "pydub", "numpy", "scipy", "demucs", "lameenc",
                "google-genai>=2.25.0"], check=False)
if not shutil.which("ffmpeg"):
    sh("apt-get -qq update && apt-get -qq install -y ffmpeg")

import numpy as np
from scipy.signal import butter, sosfiltfilt
import edge_tts
import gradio as gr
from pydub import AudioSegment
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from google import genai
from google.genai import types

SR = 44100
FR = SR * 20 // 1000          # 20 ms frame
WORK = Path(tempfile.mkdtemp(prefix="mmtts_"))
CACHE = WORK / "cache"; CACHE.mkdir(exist_ok=True)
OUT_DIR = Path("/content/outputs"); OUT_DIR.mkdir(parents=True, exist_ok=True)
SEP_CACHE = {}

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

# ---------------- Voices ----------------
VOICES = {
    "🇲🇲 Edge · Thiha (ယောက်ျား)": ("edge", "my-MM-ThihaNeural"),
    "🇲🇲 Edge · Nilar (မိန်းမ)": ("edge", "my-MM-NilarNeural"),
}
GEMINI_VOICES = {
    "Zephyr": "Bright", "Puck": "Upbeat", "Charon": "Informative", "Kore": "Firm",
    "Fenrir": "Excitable", "Leda": "Youthful", "Orus": "Firm", "Aoede": "Breezy",
    "Callirrhoe": "Easy-going", "Autonoe": "Bright", "Enceladus": "Breathy",
    "Iapetus": "Clear", "Umbriel": "Easy-going", "Algieba": "Smooth",
    "Despina": "Smooth", "Erinome": "Clear", "Algenib": "Gravelly",
    "Rasalgethi": "Informative", "Laomedeia": "Upbeat", "Achernar": "Soft",
    "Alnilam": "Firm", "Schedar": "Even", "Gacrux": "Mature",
    "Pulcherrima": "Forward", "Achird": "Friendly", "Zubenelgenubi": "Casual",
    "Vindemiatrix": "Gentle", "Sadachbia": "Lively", "Sadaltager": "Knowledgeable",
    "Sulafat": "Warm",
}
for n, d in GEMINI_VOICES.items():
    VOICES[f"✨ Gemini · {n} ({d})"] = ("gemini", n)

GEMINI_MODELS = ["gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview",
                 "gemini-2.5-pro-preview-tts", "gemini-3.8-flash-lite-tts"]

# ---------------- SRT ----------------
TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
def _ms(h, m, s, f): return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(f.ljust(3, "0")[:3])

def clean_text(t):
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"\{\\[^}]*\}", "", t)
    return re.sub(r"\s+", " ", t).strip()

def speakable(t): return bool(re.search(r"[\w\u1000-\u109F]", t))

def parse_srt(path):
    raw = open(path, "rb").read().decode("utf-8-sig", errors="ignore")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.split("\n")
        for i, l in enumerate(lines):
            m = TIME_RE.search(l)
            if m:
                g = m.groups()
                st, en = _ms(*g[:4]), _ms(*g[4:])
                cues.append(dict(i=len(cues), start=st, end=max(en, st + 100),
                                 text=clean_text(" ".join(lines[i + 1:]))))
                break
    cues.sort(key=lambda c: c["start"])
    for k, c in enumerate(cues): c["i"] = k
    return cues

def fmt_t(ms):
    s = ms // 1000
    return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"

# ---------------- TTS engines ----------------
async def _edge_save(text, voice, rate, pitch, path):
    await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(path)

def tts_edge(text, voice, rate_pct, pitch_hz, out):
    last = None
    for a in range(5):
        try:
            rate = f"{rate_pct:+d}%" if a < 3 else "+0%"
            pitch = f"{pitch_hz:+d}Hz" if a < 3 else "+0Hz"
            if os.path.exists(out): os.remove(out)
            asyncio.run(_edge_save(text, voice, rate, pitch, out))
            if os.path.exists(out) and os.path.getsize(out) > 500:
                return out
        except Exception as e:
            last = e
        time.sleep(1.5 * (a + 1))
    raise RuntimeError(f"Edge failed: {last}")

def _to_bytes(d):
    if isinstance(d, (bytes, bytearray)): return bytes(d)
    return base64.b64decode(d)

def tts_gemini(client, text, voice, model, style, out):
    new_api = model.startswith("gemini-3.8")
    last = None
    for a in range(6):
        try:
            if new_api:
                ann = {"type": "speech_metadata"}
                if style and style.strip(): ann["style"] = style.strip()
                it = client.interactions.create(
                    model=model,
                    input=[{"type": "user_input",
                            "content": [{"type": "text", "text": text, "annotations": [ann]}]}],
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": voice}]},
                )
                data = _to_bytes(it.output_audio.data)
                with open(out, "wb") as f: f.write(data)
                AudioSegment.from_file(out)
                return out
            else:
                prompt = f"{style}: {text}" if style and style.strip() else text
                r = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)))))
                pcm = r.candidates[0].content.parts[0].inline_data.data
                seg = AudioSegment(data=pcm, sample_width=2, frame_rate=24000, channels=1)
                seg.export(out, format="wav")
                return out
        except Exception as e:
            last = e
            s = str(e)
            if "404" in s or "NOT_FOUND" in s or "no longer available" in s or "AttributeError" in type(e).__name__:
                break
            time.sleep(15 * (a + 1) if ("429" in s or "RESOURCE" in s) else 3 * (a + 1))
    raise RuntimeError(f"{type(last).__name__}: {str(last)[:300]}")

# ---------------- Demucs: vocals stem (WAV · lossless) ----------------
DEMUCS_MODELS = ["htdemucs (မြန်)", "htdemucs_ft (ပိုသန့် · ၄ ဆနှေး)"]

def sep_worker(src, job, state, model):
    """state['voc'] = vocals.wav path"""
    try:
        key = (src, os.path.getsize(src), model)
        if key in SEP_CACHE and os.path.exists(SEP_CACHE[key]):
            state["pct"] = 100; state["voc"] = SEP_CACHE[key]; return
        ext = Path(src).suffix or ".mp3"
        inp = job / f"bgin{ext}"
        shutil.copy(src, inp)
        outdir = job / "sep"
        cmd = [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", model,
               "-d", DEVICE, "-o", str(outdir), str(inp)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while True:
            chunk = p.stdout.read(256)
            if not chunk: break
            txt = chunk.decode(errors="ignore")
            state["log"] = (state["log"] + txt)[-3000:]
            m = re.findall(r"(\d+)%", txt)
            if m: state["pct"] = min(99, int(m[-1]))
        p.wait()
        vc = glob.glob(str(outdir / "*" / "*" / "vocals.*"))
        if p.returncode != 0 or not vc:
            raise RuntimeError("Demucs မအောင်မြင်ပါ\n" + state["log"][-800:])
        dst = CACHE / f"vc_{abs(hash(key))}{Path(vc[0]).suffix}"
        shutil.copy(vc[0], dst)
        SEP_CACHE[key] = str(dst)
        state["pct"] = 100; state["voc"] = str(dst)
    except Exception as e:
        state["err"] = str(e)

# ---------------- Surgical speech removal ----------------
def make_sos(lo, hi):
    """စကားပြောကြိမ်နှုန်းအပိုင်း (lo..hi Hz) ကိုပဲ ဖြတ်ထုတ်မယ့် filter"""
    nyq = SR / 2
    lo = float(lo); hi = min(float(hi), nyq * 0.98)
    if lo > 0 and hi < nyq * 0.98:
        return butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    if lo > 0:
        return butter(4, lo / nyq, btype="high", output="sos")
    if hi < nyq * 0.98:
        return butter(4, hi / nyq, btype="low", output="sos")
    return None

def region_mask(nfr, cues, pad_b, pad_a):
    m = np.zeros(nfr, dtype=bool)
    for c in cues:
        s = max(0, (c["start"] - pad_b) * SR // 1000 // FR)
        e = min(nfr, ((c["end"] + pad_a) * SR // 1000) // FR + 1)
        if e > s: m[s:e] = True
    return m

def vocal_activity(vocals, nfr, sens_db):
    rms = np.zeros(nfr, dtype=np.float32)
    blk = 4000
    for b0 in range(0, nfr, blk):
        b1 = min(nfr, b0 + blk)
        x = vocals[b0 * FR: b1 * FR].astype(np.float32).mean(axis=1)
        k = len(x) // FR
        if k == 0: continue
        x = x[:k * FR].reshape(k, FR)
        rms[b0:b0 + k] = np.sqrt((x * x).mean(axis=1))
    nz = rms[rms > 1.0]
    if len(nz) == 0: return np.zeros(nfr, dtype=bool)
    ref = np.percentile(nz, 95)
    thr = ref * (10 ** (-float(sens_db) / 20))
    return rms > thr

def build_mask(vocals, n, cues, scope_idx, pad_b, pad_a, fade_ms, sens_db, strength):
    nfr = n // FR + 1
    if scope_idx == 2:                          # ဖိုင်တစ်ခုလုံး
        m = np.ones(nfr, dtype=np.float32)
    else:
        reg = region_mask(nfr, cues, int(pad_b), int(pad_a))
        if scope_idx == 0:                      # စကားရှိတဲ့နေရာပဲ
            act = vocal_activity(vocals, nfr, sens_db).astype(np.float32)
            kb = int(pad_b) // 20; ka = int(pad_a) // 20
            y = np.convolve(act, np.ones(kb + ka + 1, dtype=np.float32))
            act = (y[kb:kb + nfr] > 0)
            m = (act & reg).astype(np.float32)
        else:                                   # SRT အချိန်အကုန်
            m = reg.astype(np.float32)
    kf = max(1, int(fade_ms) // 20)
    if kf > 1:
        m = np.convolve(m, np.ones(kf, dtype=np.float32) / kf, mode="same")
    return np.clip(m * (float(strength) / 100.0), 0.0, 1.0)

def subtract_vocals(orig, vocals, m, sos):
    """base = orig − w · bandpass(vocals)   (စကားကြိမ်နှုန်းအပိုင်းပဲ နုတ်၊ bass/အထက်ပိုင်း မူရင်းအတိုင်း)"""
    n = min(len(orig), len(vocals))
    base = np.array(orig, dtype=np.int16)
    nfr = len(m)
    CH = 3000          # 60 s
    ctx = SR           # filter edge အတွက် 1 s ပိုယူ
    for c0 in range(0, nfr, CH):
        c1 = min(nfr, c0 + CH)
        mm = m[c0:c1]
        if mm.max() < 0.001: continue
        s0 = c0 * FR; s1 = min(n, c1 * FR)
        if s1 <= s0: continue
        a = max(0, s0 - ctx); b = min(n, s1 + ctx)
        v = vocals[a:b].astype(np.float32)
        if sos is not None:
            v = sosfiltfilt(sos, v, axis=0).astype(np.float32)
        v = v[s0 - a: s0 - a + (s1 - s0)]
        w = np.interp(np.arange(s0, s1), (np.arange(c0, c1) + 0.5) * FR, mm).astype(np.float32)[:, None]
        out = orig[s0:s1].astype(np.float32) - v * w
        base[s0:s1] = np.clip(out, -32768, 32767).astype(np.int16)
    runs = int(np.sum((m[1:] > 0.5) & (m[:-1] <= 0.5)) + (1 if m[0] > 0.5 else 0))
    coverage = float((m > 0.5).mean() * 100)
    return base, coverage, runs

# ---------------- Audio helpers ----------------
def trim_silence(seg, thresh=-50, keep=10):
    try:
        from pydub.silence import detect_leading_silence
        s = max(0, detect_leading_silence(seg, thresh) - keep)
        e = max(0, detect_leading_silence(seg.reverse(), thresh) - keep)
        return seg[s:len(seg) - e] if len(seg) - s - e > 80 else seg
    except Exception:
        return seg

def speed_up(seg, f):
    a = str(WORK / f"sp_{threading.get_ident()}_in.wav")
    b = a.replace("_in", "_out")
    seg.export(a, format="wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a,
                    "-filter:a", f"atempo={f:.4f}", b], check=True)
    return AudioSegment.from_file(b)

def to_np(seg):
    seg = seg.set_frame_rate(SR).set_channels(2).set_sample_width(2)
    return np.frombuffer(seg.raw_data, dtype=np.int16).reshape(-1, 2)

def apply_gain_inplace(arr, db, chunk=SR * 10):
    if abs(db) < 0.01: return
    g = 10 ** (db / 20)
    for i in range(0, len(arr), chunk):
        arr[i:i + chunk] = np.clip(arr[i:i + chunk].astype(np.float32) * g, -32768, 32767).astype(np.int16)

# ---------------- Progress HTML ----------------
STATUS = {
    "pending": ("⏳", "စောင့်ဆိုင်း", "#9aa0a6"),
    "running": ("🔊", "ထုတ်နေ", "#f59e0b"),
    "done":    ("✅", "ပြီးပြီ", "#22c55e"),
    "fail":    ("❌", "မအောင်မြင်", "#ef4444"),
    "skip":    ("⏭", "ကျော်", "#9aa0a6"),
}

def simple_progress(stage, pct, note=""):
    return f"""
<div style="font-family:sans-serif">
  <div style="font-weight:600;margin-bottom:6px">{stage}</div>
  <div style="background:rgba(128,128,128,.25);border-radius:10px;height:18px;overflow:hidden">
    <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#f59e0b,#22c55e);transition:width .3s"></div>
  </div>
  <div style="margin:6px 0;font-size:14px">{pct}% {note}</div>
</div>"""

def render(stage, cues, status, note="", errs=None):
    n = len(cues)
    done = sum(1 for s in status if s in ("done", "fail", "skip"))
    ok = status.count("done"); bad = status.count("fail"); run_ = status.count("running")
    pct = int(done * 100 / n) if n else 0
    idxs = list(range(n))
    if n > 400:
        act = [i for i in idxs if status[i] == "running"]
        last_done = [i for i in idxs if status[i] in ("done", "fail", "skip")][-40:]
        nxt = [i for i in idxs if status[i] == "pending"][:10]
        idxs = sorted(set(last_done + act + nxt))
    rows = ""
    for i in idxs:
        ic, lb, col = STATUS[status[i]]
        c = cues[i]
        rows += (f"<tr><td>{i+1}</td><td style='white-space:nowrap'>{fmt_t(c['start'])}</td>"
                 f"<td>{html.escape(c['text'][:70])}</td>"
                 f"<td style='color:{col};white-space:nowrap'>{ic} {lb}</td></tr>")
    err_html = ""
    if errs:
        err_html = ("<div style='margin-top:8px;padding:8px;border-radius:8px;background:rgba(239,68,68,.15);"
                    "font-size:12px;white-space:pre-wrap'><b>⚠️ နောက်ဆုံး error:</b>\n"
                    + html.escape(errs[-1]) + "</div>")
    return f"""
<div style="font-family:sans-serif">
  <div style="font-weight:600;margin-bottom:6px">{stage}</div>
  <div style="background:rgba(128,128,128,.25);border-radius:10px;height:18px;overflow:hidden">
    <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#6366f1,#22c55e);transition:width .3s"></div>
  </div>
  <div style="margin:6px 0;font-size:14px">{pct}% · {done}/{n} · ✅ {ok} · 🔊 {run_} · ❌ {bad} {note}</div>
  <div style="max-height:340px;overflow:auto;border:1px solid rgba(128,128,128,.3);border-radius:10px">
    <table style="width:100%;font-size:13px;border-collapse:collapse">
      <thead><tr style="position:sticky;top:0;background:rgba(99,102,241,.25)">
        <th>#</th><th>အချိန်</th><th>စာသား</th><th>အခြေအနေ</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
  {err_html}
</div>"""

# ---------------- Main pipeline ----------------
def get_key(k):
    if k and k.strip(): return k.strip()
    if os.environ.get("GEMINI_API_KEY"): return os.environ["GEMINI_API_KEY"]
    try:
        from google.colab import userdata
        return userdata.get("GEMINI_API_KEY")
    except Exception:
        return ""

SCOPES = ["စကားရှိတဲ့နေရာပဲ ဖျက် (AI ရှာ + SRT · အကြံပြု)",
          "SRT အချိန်အတွင်း အကုန်ဖျက်",
          "ဖိုင်တစ်ခုလုံး ဖျက်"]

def run(srt_file, bg_file, mode, clean_bg, dmodel, clean_scope, strength, sens_db,
        lo_hz, hi_hz, pad_before, pad_after, fade_ms,
        voice_label, speed_pct, pitch_hz, g_key, g_model, g_style,
        workers, fit_on, max_speed, borrow_gap, offset_ms, bg_db, voice_db):
    HIDE = gr.DownloadButton(visible=False)
    KEEP = gr.update()

    if not srt_file:
        yield "<b>⚠️ SRT ဖိုင် တင်ပါ</b>", HIDE, None; return
    use_bg = mode.startswith("နောက်ခံ")
    if use_bg and not bg_file:
        yield "<b>⚠️ နောက်ခံ MP3 ဖိုင်ကိုလည်း တင်ပါ (သို့) 'အသံတိတ်' ကို ရွေးပါ</b>", HIDE, None; return

    cues = parse_srt(srt_file)
    if not cues:
        yield "<b>⚠️ SRT ထဲမှာ စာတန်း မတွေ့ပါ</b>", HIDE, None; return

    engine, voice = VOICES[voice_label]
    client = None
    if engine == "gemini":
        key = get_key(g_key)
        if not key:
            yield "<b>⚠️ Gemini API key ထည့်ပါ</b>", HIDE, None; return
        client = genai.Client(api_key=key)
        workers = min(int(workers), 3)
        first = next((c for c in cues if speakable(c["text"])), None)
        if first:
            yield simple_progress("🔎 Gemini ကို စမ်းနေသည် ...", 5), HIDE, None
            try:
                tts_gemini(client, first["text"][:80], voice, g_model, g_style, str(WORK / "gtest.wav"))
            except Exception as e:
                msg = html.escape(str(e))
                hint = ""
                if "404" in msg or "NOT_FOUND" in msg:
                    hint = "<br>👉 Model နာမည် မမှန်ပါ (သို့) ပိတ်သွားပြီ။ <b>gemini-3.8-flash-tts</b> ကို ရွေးပါ။"
                elif "403" in msg or "API key" in msg or "PERMISSION" in msg:
                    hint = "<br>👉 API key မမှန်ပါ (သို့) ဒီ model အတွက် ခွင့်မရှိပါ။"
                elif "429" in msg or "RESOURCE" in msg:
                    hint = "<br>👉 Quota / rate limit ပြည့်နေပါတယ်။ ခဏစောင့်ပါ (သို့) billing ဖွင့်ပါ။"
                elif "interactions" in msg or "output_audio" in msg:
                    hint = "<br>👉 google-genai version အဟောင်းဖြစ်နိုင်ပါတယ်။ Runtime → Restart session လုပ်ပြီး ပြန် run ပါ။"
                yield (f"<b>❌ Gemini အလုပ်မလုပ်ပါ</b>{hint}<pre style='white-space:pre-wrap;font-size:12px'>{msg}</pre>"), HIDE, None
                return

    stem = Path(srt_file).stem
    job = WORK / f"job_{int(time.time())}"; job.mkdir(parents=True, exist_ok=True)
    n = len(cues)
    status = ["pending"] * n
    paths = [None] * n
    errs = []
    for c in cues:
        if not speakable(c["text"]): status[c["i"]] = "skip"

    # ---- Stage 0: Demucs (vocals stem) ----
    orig_bg = bg_file
    voc_path = None
    if use_bg and clean_bg:
        state = {"pct": 0, "log": "", "voc": None, "err": None}
        mname = dmodel.split(" ")[0]
        th = threading.Thread(target=sep_worker, args=(bg_file, job, state, mname), daemon=True)
        th.start()
        warn = "" if DEVICE == "cuda" else " · ⚠️ CPU နဲ့ဆိုနှေးမယ် (Runtime → T4 GPU ရွေးပါ)"
        while th.is_alive():
            time.sleep(0.7)
            yield simple_progress(f"⓪ နောက်ခံထဲက စကားပြောကို ခွဲထုတ်နေသည် ({mname}) ...",
                                  state["pct"], f"· {DEVICE.upper()}{warn}"), HIDE, None
        if state["err"] or not state["voc"]:
            yield f"<b>❌ စကားပြောဖျက်လို့ မရပါ</b><pre style='white-space:pre-wrap'>{html.escape(str(state['err']))}</pre>", HIDE, None
            return
        voc_path = state["voc"]

    def work(c):
        i = c["i"]; status[i] = "running"
        try:
            if engine == "edge":
                p = tts_edge(c["text"], voice, int(speed_pct), int(pitch_hz), str(job / f"{i}.mp3"))
            else:
                p = tts_gemini(client, c["text"], voice, g_model, g_style, str(job / f"{i}.wav"))
            paths[i] = p; status[i] = "done"
        except Exception as e:
            status[i] = "fail"
            errs.append(f"[စာတန်း {i+1}] {e}")
            print(f"[cue {i+1}] {e}")

    yield render("1/3 · အသံထုတ်နေသည် ...", cues, status, errs=errs), HIDE, None

    todo = [c for c in cues if status[c["i"]] != "skip"]
    ex = ThreadPoolExecutor(max_workers=int(workers))
    pending = {ex.submit(work, c) for c in todo}
    last = 0
    while pending:
        _, pending = wait(pending, timeout=0.6, return_when=FIRST_COMPLETED)
        if time.time() - last > 0.6:
            last = time.time()
            yield render("1/3 · အသံထုတ်နေသည် ...", cues, status, errs=errs), KEEP, KEEP
    ex.shutdown()

    if status.count("done") == 0:
        yield render("❌ အသံတစ်ကြောင်းမှ မထွက်ပါ", cues, status, errs=errs), HIDE, None
        return

    yield render("2/3 · အချိန်အတိုင်း ပေါင်းစပ်နေသည် ...", cues, status, errs=errs), KEEP, KEEP

    # ---- load segments (trim / fit) ----
    segs = {}
    overlap = 0
    for c in cues:
        i = c["i"]
        if status[i] != "done": continue
        try:
            seg = trim_silence(AudioSegment.from_file(paths[i]))
            own = c["end"] - c["start"]
            nxt = cues[i + 1]["start"] if i + 1 < n else None
            gap_room = (nxt - c["start"] - 80) if nxt is not None else own + 3000
            avail = max(own, gap_room) if borrow_gap else own
            avail = max(avail, 300)
            if fit_on and len(seg) > avail:
                f = min(len(seg) / avail, float(max_speed))
                if f > 1.02: seg = speed_up(seg, f)
            if nxt is not None and len(seg) > (nxt - c["start"]):
                overlap += 1
            segs[i] = to_np(seg + float(voice_db))
        except Exception as e:
            status[i] = "fail"; errs.append(f"[mix {i+1}] {e}")

    off = int(offset_ms)
    def pos_of(i): return max(0, (cues[i]["start"] + off) * SR // 1000)

    # ---- base track ----
    total = max([pos_of(i) + len(a) for i, a in segs.items()] + [SR])
    region_note = ""
    if use_bg:
        orig = to_np(AudioSegment.from_file(orig_bg))
        if voc_path:
            vocals = to_np(AudioSegment.from_file(voc_path))
            sidx = SCOPES.index(clean_scope)
            m = build_mask(vocals, len(orig), cues, sidx, pad_before, pad_after,
                           fade_ms, sens_db, strength)
            sos = make_sos(lo_hz, hi_hz)
            bg, cov, runs = subtract_vocals(orig, vocals, m, sos)
            region_note = (f"· 🧹 စကားဖျက်ထားတဲ့ အချိန် {cov:.0f}% ({runs} နေရာ) · "
                           f"ဖျက်တဲ့ကြိမ်နှုန်း {int(lo_hz)}–{int(hi_hz)} Hz · ကျန်တာ မူရင်းအတိုင်း ")
            del vocals, m
        else:
            bg = np.array(orig, dtype=np.int16)
        del orig
        apply_gain_inplace(bg, float(bg_db))
        base = np.zeros((max(len(bg), total + SR // 2), 2), dtype=np.int16)
        base[:len(bg)] = bg
        del bg
    else:
        base = np.zeros((total + SR // 2, 2), dtype=np.int16)

    for i, a in segs.items():
        pos = pos_of(i)
        end = pos + len(a)
        mix = base[pos:end].astype(np.int32) + a.astype(np.int32)
        base[pos:end] = np.clip(mix, -32768, 32767).astype(np.int16)

    yield render("3/3 · MP3 ထုတ်နေသည် ...", cues, status, errs=errs), KEEP, KEEP
    out = OUT_DIR / f"{stem}.mp3"
    AudioSegment(data=base.tobytes(), sample_width=2, frame_rate=SR, channels=2)\
        .export(str(out), format="mp3", bitrate="192k")
    shutil.rmtree(job, ignore_errors=True)

    bad = status.count("fail")
    note = region_note
    if bad: note += f"· ⚠️ မအောင်မြင် {bad} ကြောင်း "
    if overlap:
        note += (f"· ⚠️ {overlap} ကြောင်းက နောက်စာတန်းနဲ့ ထပ်နေ (စာသားရှည်လွန်း — "
                 f"Edge speed ကို တိုး / max speed တိုး / စာသားတိုပါ) ")
    if off: note += f"· offset {off:+d}ms "
    yield (render(f"🎉 ပြီးပါပြီ → {out.name}", cues, status, note, errs=errs),
           gr.DownloadButton(label=f"⬇️ {out.name} ကို Download", value=str(out), visible=True),
           str(out))

# ---------------- UI ----------------
CSS = """
.gradio-container{max-width:980px !important;margin:auto}
#go{font-size:18px;padding:14px}
#dl{font-size:18px}
@media(max-width:640px){.gradio-container{padding:6px !important}}
"""
with gr.Blocks(title="Myanmar SRT → MP3", theme=gr.themes.Soft(primary_hue="indigo"), css=CSS) as demo:
    gr.Markdown("# 🎙️ Myanmar SRT → MP3 Studio\nSRT ထဲက အချိန်အတိုင်း မြန်မာအသံထုတ်ပေးမယ်။ စကားမပြောတဲ့နေရာ အသံတိတ် (သို့) နောက်ခံ MP3 ကို copy ယူမယ်။")
    with gr.Row():
        srt_in = gr.File(label="① SRT ဖိုင်", file_types=[".srt"], type="filepath")
        bg_in = gr.File(label="② မူရင်း MP3 (နောက်ခံအတွက်) — မရှိရင် မတင်ပါနဲ့", file_types=["audio"], type="filepath")
    mode = gr.Radio(["အသံတိတ်", "နောက်ခံ MP3 ကို copy ယူ"], value="အသံတိတ်", label="စကားမပါတဲ့နေရာ")
    clean = gr.Checkbox(value=True,
                        label="🧹 မူရင်း MP3 ထဲက တရုတ်စကားပြောကိုပဲ ဖျက် (Demucs · GPU ဆို မြန်)")
    with gr.Accordion("🧹 စကားဖျက်ပုံ setting", open=True):
        dmodel = gr.Dropdown(DEMUCS_MODELS, value=DEMUCS_MODELS[0], label="Demucs model (ft = စကားကို ပိုသန့်ခွဲ၊ သီချင်းပါမသွား)")
        scope = gr.Radio(SCOPES, value=SCOPES[0], label="ဖျက်မယ့်နေရာ")
        lo = gr.Slider(0, 400, value=100, step=10,
                       label="ဒီ Hz အောက်ကို မူရင်းအတိုင်းထား (bass/ဗုံ) · မြင့်ရင် bass ပိုကျန်")
        hi = gr.Slider(3000, 20000, value=7500, step=500,
                       label="ဒီ Hz အထက်ကို မူရင်းအတိုင်းထား (တောက်ပတဲ့ effect/cymbal) · နိမ့်ရင် အထက်ပိုကျန်")
        strength = gr.Slider(0, 100, value=100, step=5,
                             label="စကားဖျက်အား % (လျှော့ရင် နောက်ခံ ပိုကျန်၊ စကားသံလည်း အနည်းငယ်ကျန်နိုင်)")
        sens = gr.Slider(15, 50, value=30, step=1,
                         label="စကားရှာဖွေမှု အာရုံခံနိုင်စွမ်း (dB) · မြင့်ရင် ပိုများများဖျက်၊ နိမ့်ရင် ပိုနည်းနည်းဖျက်")
        padb = gr.Slider(0, 1000, value=100, step=50, label="စကားမစခင် ဘယ်လောက်စောဖျက်မလဲ (ms)")
        pada = gr.Slider(0, 1000, value=150, step=50, label="စကားပြီးနောက် ဘယ်လောက်ဆက်ဖျက်မလဲ (ms)")
        fade = gr.Slider(20, 500, value=100, step=20, label="မူရင်း ↔ ဖျက်ပြီး ကူးပြောင်းတဲ့ crossfade (ms)")
    voice = gr.Dropdown(list(VOICES.keys()), value=list(VOICES.keys())[1], label="အသံ (Voice)")
    with gr.Accordion("⚙️ Edge setting", open=True):
        speed = gr.Slider(-50, 50, value=0, step=5, label="Edge အမြန်နှုန်း % (အနှုတ် = နှေး · စာတန်းနဲ့မကိုက်ရင် 0 ~ +10 ထားပါ)")
        pitch = gr.Slider(-30, 30, value=0, step=1, label="Edge Pitch (Hz)")
    with gr.Accordion("✨ Gemini setting", open=False):
        gkey = gr.Textbox(label="Gemini API Key", type="password", placeholder="AIza...")
        gmodel = gr.Dropdown(GEMINI_MODELS, value="gemini-3.8-flash-tts", allow_custom_value=True,
                             label="Model (မြန်မာစကား = gemini-3.8-flash-tts)")
        gstyle = gr.Textbox(value="speaking slowly, calm documentary narrator",
                            label="အသံ style (တိုတိုပဲထားပါ · အလွတ်ထားလည်းရ)")
    with gr.Accordion("⏱️ အချိန်ကိုက် (Sync)", open=True):
        offset = gr.Slider(-1500, 1500, value=0, step=50,
                           label="အသံစတင်ချိန် offset (ms) · အနှုတ် = စောစေ · အပေါင်း = နောက်ကျစေ")
        fit = gr.Checkbox(value=True, label="အသံရှည်ရင် အလိုအလျောက် မြန်အောင်လုပ်")
        borrow = gr.Checkbox(value=True, label="နောက်စာတန်း မစခင်အထိ နေရာယူခွင့်ပေး (မြန်အောင်လုပ်ရတာ နည်းစေ)")
        maxsp = gr.Slider(1.0, 2.0, value=1.5, step=0.05, label="အများဆုံး မြန်နှုန်း (x)")
    with gr.Accordion("🎚️ Mix setting", open=False):
        workers = gr.Slider(1, 8, value=4, step=1, label="တပြိုင်နက် ထုတ်မယ့် အရေအတွက် (Gemini ဆို အများဆုံး 3)")
        bgdb = gr.Slider(-30, 12, value=0, step=1, label="နောက်ခံ အသံ volume (dB) · 0 = မူရင်းအတိုင်း")
        vdb = gr.Slider(-10, 10, value=0, step=1, label="မြန်မာစကားသံ volume (dB)")
    btn = gr.Button("🚀 MP3 ထုတ်မယ်", variant="primary", elem_id="go")
    prog = gr.HTML()
    out_file = gr.DownloadButton("⬇️ MP3 Download", variant="primary", size="lg",
                                 visible=False, elem_id="dl")
    out_audio = gr.Audio(label="နားထောင်ကြည့်ရန်", type="filepath")
    btn.click(run, [srt_in, bg_in, mode, clean, dmodel, scope, strength, sens, lo, hi, padb, pada, fade,
                    voice, speed, pitch, gkey, gmodel, gstyle,
                    workers, fit, maxsp, borrow, offset, bgdb, vdb], [prog, out_file, out_audio])

# ---------------- Launch + Cloudflare ----------------
def start_tunnel(port):
    if not os.path.exists("/usr/local/bin/cloudflared"):
        sh("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/"
           "cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")
    p = subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url, t0 = None, time.time()
    for line in p.stdout:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m: url = m.group(0); break
        if time.time() - t0 > 60: break
    threading.Thread(target=lambda: [None for _ in p.stdout], daemon=True).start()
    return url

PORT = 7860
demo.queue()
demo.launch(server_name="127.0.0.1", server_port=PORT, prevent_thread_lock=True,
            quiet=True, allowed_paths=[str(OUT_DIR)])
time.sleep(2)
link = start_tunnel(PORT)
print("\n" + "=" * 60)
print("🖥️ Demucs device :", DEVICE.upper())
print("🌐 Cloudflare link :", link or "❌ tunnel မရပါ — cell ကို ပြန် run ကြည့်ပါ")
print("=" * 60)
while True:
    time.sleep(3600)
