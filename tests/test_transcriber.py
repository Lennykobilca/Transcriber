"""Tests for Transcriber's core (no microphone, speakers, models or desktop windows needed)."""
import numpy as np
import pytest


def test_voiceprint_features_shape():
    from transcriber.voicematch import fbank
    f = fbank((np.random.default_rng(0).standard_normal(16000) * 0.05).astype(np.float32))
    assert f.shape == (98, 80) and abs(float(f.mean())) < 1e-3


def test_microphone_list_on_linux(monkeypatch):
    """Linux: every input PortAudio offers through ALSA, once each (the cards plus pulse / pipewire / default)."""
    from transcriber import audio
    monkeypatch.setattr(audio, "IS_WINDOWS", False)
    apis = [{"name": "ALSA", "default_input_device": 3}]
    devs = [dict(name="HDA Intel PCH: ALC892 Analog (hw:0,0)", hostapi=0, max_input_channels=2, default_samplerate=44100),
            dict(name="HDA Intel PCH: HDMI 0 (hw:0,3)", hostapi=0, max_input_channels=0, default_samplerate=44100),
            dict(name="USB Audio: - (hw:1,0)", hostapi=0, max_input_channels=1, default_samplerate=48000),
            dict(name="pulse", hostapi=0, max_input_channels=32, default_samplerate=44100),
            dict(name="default", hostapi=0, max_input_channels=32, default_samplerate=44100)]
    monkeypatch.setattr(audio.sd, "query_hostapis", lambda *a: apis if not a else apis[a[0]])
    monkeypatch.setattr(audio.sd, "query_devices", lambda *a, **k: devs if not a else devs[a[0]])
    assert audio.list_input_devices() == ["default", "HDA Intel PCH: ALC892 Analog (hw:0,0)", "pulse", "USB Audio: - (hw:1,0)"]


def test_microphone_list_matches_windows(monkeypatch):
    from transcriber import audio
    monkeypatch.setattr(audio, "IS_WINDOWS", True)                       # (the Windows rules, checked on any system)
    apis = [{"name": "MME", "default_input_device": 0}, {"name": "Windows WASAPI", "default_input_device": 5},
            {"name": "Windows WDM-KS", "default_input_device": 8}]
    devs = [dict(name="Microsoft Sound Mapper - Input", hostapi=0, max_input_channels=2, default_samplerate=44100),
            dict(name="Microphone Array (Realtek", hostapi=0, max_input_channels=2, default_samplerate=44100),
            dict(name="Speakers", hostapi=1, max_input_channels=0, default_samplerate=48000),
            dict(name="Headset (USB Audio)", hostapi=1, max_input_channels=1, default_samplerate=48000),
            dict(name="Stereo Mix (Realtek HD Audio Stereo input)", hostapi=2, max_input_channels=2, default_samplerate=48000),
            dict(name="Microphone Array (Realtek(R) Audio)", hostapi=1, max_input_channels=2, default_samplerate=48000),
            dict(name="Line In (Realtek HD Audio Line input)", hostapi=2, max_input_channels=2, default_samplerate=44100),
            dict(name="Microphone Array (Realtek(R) Audio)", hostapi=2, max_input_channels=2, default_samplerate=48000),
            dict(name="Microphone Array (Realtek(R) Audio)", hostapi=2, max_input_channels=2, default_samplerate=44100)]
    devs = [devs[0], devs[1], devs[2], devs[3], devs[4], devs[5], devs[6], devs[7], devs[8]]
    monkeypatch.setattr(audio.sd, "query_hostapis", lambda *a: apis if not a else apis[a[0]])
    monkeypatch.setattr(audio.sd, "query_devices", lambda *a, **k: devs if not a else devs[a[0]])
    assert audio.list_input_devices() == ["Headset (USB Audio)", "Microphone Array (Realtek(R) Audio)"]
    assert audio.default_input_name() == "Microphone Array (Realtek(R) Audio)"
    assert audio._resolve_device("") == 5
    assert audio._resolve_device("Microphone Array (Realtek") == 1 or audio._resolve_device("Microphone Array (Realtek") == 5   # older truncated name still maps


def test_respeaker_xvf3800_records_its_right_channel(monkeypatch):
    """The reSpeaker XVF3800's left channel clips; its right channel is opened first and is the one recorded."""
    from transcriber import audio
    monkeypatch.setattr(audio, "IS_WINDOWS", False)
    apis = [{"name": "ALSA", "default_input_device": 0}]
    devs = [dict(name="reSpeaker XVF3800 4-Mic Array: USB Audio (hw:0,0)", hostapi=0, max_input_channels=2, default_samplerate=16000),
            dict(name="HDA Intel PCH: ALC892 Analog (hw:1,0)", hostapi=0, max_input_channels=2, default_samplerate=44100)]
    monkeypatch.setattr(audio.sd, "query_hostapis", lambda *a: apis if not a else apis[a[0]])
    monkeypatch.setattr(audio.sd, "query_devices", lambda *a, **k: devs if not a else devs[a[0]])
    m = audio.Mic(lambda b: None)
    label, dev, kw = m.plan("reSpeaker XVF3800 4-Mic Array: USB Audio (hw:0,0)")[0]
    assert dev == 0 and kw == dict(rate=16000, channels=2, use_channel=1) and "channel 2 of 2" in label
    assert all("use_channel" not in kw for _, _, kw in m.plan("HDA Intel PCH: ALC892 Analog (hw:1,0)"))     # other microphones: as before

    got = []
    m = audio.Mic(got.append)
    m._rate, m._use_channel = 16000, 1
    left, right = np.full(audio.BLOCK, 0.9, np.float32), np.full(audio.BLOCK, 0.2, np.float32)
    m._callback(np.stack([left, right], axis=1), audio.BLOCK, None, None)
    assert len(got) == 1 and np.allclose(got[0], 0.2)                               # the right channel, though the left is louder


def test_a_channel_chosen_in_settings_comes_before_the_known_best_one(monkeypatch):
    from transcriber import audio
    monkeypatch.setattr(audio, "IS_WINDOWS", False)
    apis = [{"name": "ALSA", "default_input_device": 0}]
    devs = [dict(name="reSpeaker XVF3800 4-Mic Array: USB Audio (hw:0,0)", hostapi=0, max_input_channels=2, default_samplerate=16000)]
    monkeypatch.setattr(audio.sd, "query_hostapis", lambda *a: apis if not a else apis[a[0]])
    monkeypatch.setattr(audio.sd, "query_devices", lambda *a, **k: devs if not a else devs[a[0]])
    m = audio.Mic(lambda b: None)
    m.channel = 0
    label, _, kw = m.plan(devs[0]["name"])[0]
    assert kw["use_channel"] == 0 and "chosen in Settings" in label
    assert audio.channel_count(devs[0]["name"]) == 2


def test_automatic_channel_avoids_a_clipping_channel_and_does_not_flip_flop():
    """A microphone array with no known best channel: the loud channel that keeps hitting the top loses to a clean one, and a channel
    that is only a little louder for a moment doesn't make the recording jump between channels."""
    from transcriber import audio
    rng = np.random.default_rng(1)
    m = audio.Mic(lambda b: None)
    m._rate = 16000

    def feed(blocks, gains, clip_ch=None):
        picked = []
        for _ in range(blocks):
            x = rng.standard_normal((audio.BLOCK, len(gains))).astype(np.float32) * np.array(gains, np.float32)
            if clip_ch is not None:
                x[::40, clip_ch] = 1.0                                              # 2.5 % of its samples at the top
            m._callback(np.clip(x, -1, 1), audio.BLOCK, None, None)
            picked.append(m._cur_ch)
        return picked
    assert feed(150, [0.3, 0.15], clip_ch=0)[-1] == 1                               # louder, but clipping -> the clean channel
    m._cur_ch, m._ch_energy, m._ch_clip = None, np.zeros(8), np.zeros(8)
    assert feed(100, [0.1, 0.12])[-1] in (0, 1)
    first = m._cur_ch
    assert set(feed(100, [0.12, 0.1] if first == 1 else [0.1, 0.12])) == {first}   # the other one 1.6 dB louder: stays put
    other = 1 - first
    gains = [0.0, 0.0]; gains[other], gains[first] = 0.3, 0.05                     # the other one now clearly (15 dB) better: moves
    assert feed(200, gains)[-1] == other


def test_transcribe_helpers(tmp_path):
    import wave
    import numpy as np
    from transcriber import transcribe as tr
    assert tr.stamp(3725) == "01:02:05"
    x = np.ones(16000 * 40, dtype=np.float32) * 0.3
    x[16000 * 30:16000 * 30 + 4000] = 0.0                              # a pause at 30 s
    cut = tr.quietest_cut(x, 25 * 16000, 40 * 16000)
    assert abs(cut - (30 * 16000 + 2000)) < 3200
    p = tmp_path / "t.wav"
    with wave.open(str(p), "wb") as w:                                  # 8 kHz stereo is converted to 16 kHz mono
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes((np.zeros((8000, 2)) + 1000).astype("<i2").tobytes())
    a = tr.read_wav_16k(str(p))
    assert a.ndim == 1 and abs(len(a) - 16000) <= 2


def test_transcriber_chunks_and_files(tmp_path, monkeypatch):
    import time
    import numpy as np
    from transcriber import transcribe as tr
    monkeypatch.setattr(tr, "TRANSCRIPTS_DIR", tmp_path)

    class FakeASR:
        def transcribe(self, a): return f"{len(a) / 16000:.0f}s"
    events = []
    t = tr.Transcriber(FakeASR(), lambda k, v: events.append(k), keep_audio=True, max_minutes=0)
    t.start("x")
    for _ in range(16000 * 100 // 512):
        t.feed(np.random.default_rng(1).normal(0, 0.05, 512).astype(np.float32))
    t.stop()
    for _ in range(50):
        if "transcribe_done" in events: break
        time.sleep(0.1)
    lines = [l for l in (t.folder / "transcript.txt").read_text("utf-8").splitlines() if l.startswith("[")]
    assert len(lines) >= 3 and lines[0].startswith("[00:00:00]")      # a 100 s recording is cut into several pieces
    assert (t.folder / "recording.wav").exists()


def test_diarize_clustering_and_render():
    import numpy as np
    from transcriber import diarize as dz
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=256), rng.normal(size=256)
    vecs = np.array([x / np.linalg.norm(x) for x in [a + rng.normal(0, .15, 256) for _ in range(8)] + [b + rng.normal(0, .15, 256) for _ in range(8)]], dtype=np.float32)
    lab = dz.cluster(vecs, np.ones(16))
    assert len(set(lab[:8])) == 1 and len(set(lab[8:])) == 1 and lab[0] != lab[8]
    assert len(set(dz.cluster(vecs, np.ones(16), 1))) == 1
    # words -> turns with a fake embedder that "hears" the speaker from the audio value
    words = [(i * 0.5, f"w{i}") for i in range(20)] + [(20 + i * 0.5, f"v{i}") for i in range(20)]
    audio = np.concatenate([np.full(16000 * 10, 0.1, dtype=np.float32), np.full(16000 * 20, -0.1, dtype=np.float32)])
    voices = {1: a / np.linalg.norm(a), -1: b / np.linalg.norm(b)}
    embed = lambda x: voices[1 if x.mean() > 0 else -1].astype(np.float32) + np.random.default_rng(int(abs(x[:5]).sum() * 1e4) % 99).normal(0, .02, 256).astype(np.float32)
    r = dz.diarize(words, audio, embed)
    assert len(r["speakers"]) == 2 and r["turns"][0]["spk"] == 1 and r["turns"][-1]["spk"] == 2
    assert dz.render(r).startswith("[00:00:00] Speaker 1: w0 w1")


def test_notes_sections_and_map_reduce():
    from transcriber import notes
    text = "\n".join(f"[00:{i // 60:02d}:{i % 60:02d}] " + "word " * 60 for i in range(40))
    secs = notes.sections(text, 1000)
    assert all(len(s) <= 1000 for s in secs) and len(secs) > 3
    calls = []

    class FakeLLM:
        class s: llm_enabled = True
        last_error = ""
        def available(self): return True
        def generate(self, system, user, n=500, t=0.2):
            calls.append(system[:20]); return "- - point one\n* point two"
    md = notes.make_notes(FakeLLM(), text, title="t")
    assert md.startswith("# Meeting notes - t") and "## Summary" not in md.split("## Detailed")[1]
    assert "- - " not in md and len(calls) == len(notes.sections(text)) + 1   # per-section calls + merge rounds + the final write-up


def test_diarize_from_segments():
    from transcriber import diarize as dz
    words = [(0.0, "Hello"), (0.5, "there."), (3.0, "Hi"), (3.4, "yeah"), (4.0, "right.")]
    segs = [(0.0, 2.0, 1), (2.9, 5.0, 0), (3.3, 3.9, 1)]               # speaker 1 interjects "yeah" inside speaker 0's stretch
    assert dz.assign_words(words, segs) == [1, 1, 0, 1, 0]
    r = dz.diarize_segments(words, segs)
    assert [t["spk"] for t in r["turns"]] == [1, 2, 1, 2] and r["turns"][2]["text"] == "yeah"     # (the interjection is kept)
    assert dz.diarize_segments([], [])["turns"] == []


def test_cluster_folds_fragments_and_honours_count():
    import numpy as np
    from transcriber import diarize as dz
    rng = np.random.default_rng(5)
    voices = [rng.normal(size=64) for _ in range(2)]
    def mk(v, n, noise=0.25): return [v / np.linalg.norm(v) + rng.normal(0, noise / 8, 64) for _ in range(n)]
    vecs = np.array(mk(voices[0], 30) + mk(voices[1], 20) + [rng.normal(size=64) for _ in range(3)], dtype=np.float32)   # 2 real voices + 3 stray fragments
    w = np.ones(len(vecs))
    lab = dz.cluster(vecs, w, 0, 0.7, 0.06)
    assert len(set(lab)) == 2 and len(set(lab[:30])) == 1 and len(set(lab[30:50])) == 1       # fragments folded into the real speakers
    assert len(set(dz.cluster(vecs, w, 2, 0.7, 0.0))) == 2                                      # told 2: the smallest clusters are absorbed
    assert len(set(dz.cluster(vecs, w, 3, 0.7, 0.06))) == 3                                     # told 3 (found 2): the most spread-out one is split


def test_merge_and_shares():
    from transcriber import diarize as dz
    r = {"speakers": {"1": "Ann", "2": "Bob", "3": "Speaker 3"}, "turns": [
        {"t": 0, "spk": 1, "text": "one two three four"}, {"t": 5, "spk": 3, "text": "five six"}, {"t": 9, "spk": 2, "text": "seven"}, {"t": 12, "spk": 3, "text": "eight"}]}
    sh = dz.speaker_shares(r)
    assert abs(sh["1"] - 0.5) < 1e-9 and abs(sh["3"] - 0.375) < 1e-9
    m = dz.merge_speakers(r, {"3": "1"})
    assert [t["spk"] for t in m["turns"]] == [1, 2, 1] and m["turns"][0]["text"] == "one two three four five six" and "3" not in m["speakers"]
    assert dz.render(m).splitlines()[0].startswith("[00:00:00] Ann: one two three four five six")


def test_new_recording_while_previous_is_finishing(tmp_path, monkeypatch):
    """Stopping a recording and starting the next one at once must keep the two completely separate."""
    import json
    import time
    import numpy as np
    from transcriber import transcribe as tr
    monkeypatch.setattr(tr, "TRANSCRIPTS_DIR", tmp_path)

    class SlowASR:
        def transcribe_words(self, a):
            time.sleep(0.15); who = "A" if a.mean() > 0.15 else "B"
            return f"{who}-piece", [(0.5, f"{who}-piece")]
    events, finished = [], []
    t = tr.Transcriber(SlowASR(), lambda k, v: events.append((k, v)), True, 0)
    t.on_finished = lambda folder, audio, diar=None: (time.sleep(0.3), finished.append(str(folder)))
    def rec(label, level, secs):
        folder = t.start(label)
        for _ in range(int(secs * 16000 / 512)):
            t.feed(np.full(512, level, dtype=np.float32))
        return folder
    fa = rec("A", 0.2, 70); t.stop()
    fb = rec("B", 0.1, 40)                                          # starts while A's pieces are still being recognised
    t.stop()
    for _ in range(100):
        if len(finished) == 2: break
        time.sleep(0.1)
    assert len(finished) == 2 and set(finished) == {str(fa), str(fb)}
    ta, tb = (fa / "transcript.txt").read_text("utf-8"), (fb / "transcript.txt").read_text("utf-8")
    assert "A-piece" in ta and "B-piece" not in ta and "B-piece" in tb and "A-piece" not in tb
    assert all("A" in w for _t, w in json.load(open(fa / "words.json"))["words"])
    assert all("B" in w for _t, w in json.load(open(fb / "words.json"))["words"])


def test_live_diarizer_blocks_and_windows(monkeypatch):
    import numpy as np
    from transcriber import incremental, sherpa_diar
    calls = []

    def fake_segments(audio, n, progress, threads=4, **k):
        calls.append((len(audio) / 16000, threads))
        return [(1.0, 4.0, 0), (6.0, 9.0, 1)]                       # two stretches per block (block-local times)
    monkeypatch.setattr(sherpa_diar, "segments", fake_segments)
    rng = np.random.default_rng(0)
    embed = lambda a: (lambda v: v / np.linalg.norm(v))(rng.normal(size=256).astype(np.float32))
    d = incremental.LiveDiarizer(lambda threads: embed, 2, 6)
    block = np.zeros(512, dtype=np.float32) + 0.1
    for i in range(int(13 * 60 * 16000 / 512)):                    # 13 minutes arrive in 512-sample blocks
        d.feed(block if (i % 400) else block * 0)                 # (a quiet block now and then = a place to cut)
    wins = d.finish()
    secs = [c[0] for c in calls]
    assert len(calls) == 3 and all(240 <= s <= 300 for s in secs[:2]) and secs[2] > 150             # two ~4-5 minute blocks, then the rest
    assert abs(sum(secs) - 13 * 60) < 1.0                                                            # nothing lost, nothing counted twice
    starts = [w[0] for w in wins]
    assert starts == sorted(starts) and len(wins) >= 2 * 3 * 1 and 480 < wins[-1][0] < 540 and 240 < wins[2][0] < 310    # windows carry whole-recording times (block 2 starts at 4-5 min, block 3 at 8-9 min)
    assert d.blocks_done == 3 and all(w[2] is not None for w in wins)
    assert calls[0][1] == 2 and calls[-1][1] == 6                                                    # fewer threads while recording, all of them at the end


def test_live_diarizer_failure_and_cancel(monkeypatch):
    import numpy as np
    from transcriber import incremental, sherpa_diar
    monkeypatch.setattr(sherpa_diar, "segments", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no models")))
    d = incremental.LiveDiarizer(lambda t: (lambda a: None), 2, 2)
    for _ in range(int(10 * 16000 / 512)): d.feed(np.zeros(512, dtype=np.float32))
    try:
        d.finish(); assert False, "should have raised"
    except RuntimeError as e:
        assert "no models" in str(e)
    d2 = incremental.LiveDiarizer(lambda t: (lambda a: None), 2, 2); d2.cancel()
    try:
        d2.finish(); assert False
    except RuntimeError:
        pass


def test_voiceprint_cache_and_relabel_without_audio(tmp_path):
    import numpy as np
    from transcriber import diarize as dz
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=256), rng.normal(size=256)
    mk = lambda v: (v + rng.normal(0, .3, 256)) / np.linalg.norm(v + rng.normal(0, .3, 256))
    wins = [(i * 4.0, i * 4.0 + 3.0, mk(a if i % 2 == 0 else b).astype(np.float32)) for i in range(40)] + [(200.0, 201.0, None)]
    dz.save_windows(tmp_path, wins)
    back = dz.load_windows(tmp_path)
    assert len(back) == 41 and back[-1][2] is None and abs(back[3][0] - 12.0) < 1e-3 and np.allclose(back[0][2], wins[0][2])
    words = [(i * 4.0 + 0.5, f"w{i}") for i in range(40)]
    segs = dz.group_windows(back, 0)
    r = dz.diarize_segments(words, segs, wins=back, me=(a / np.linalg.norm(a)).astype(np.float32))
    assert len(r["speakers"]) == 2 and "You" in r["speakers"].values()                                # grouped and YOU recognised, with no audio at all
    r1 = dz.diarize_segments(words, dz.group_windows(back, 1), wins=back)
    assert len(r1["speakers"]) == 1                                                                   # "there was only one speaker" re-labels at once


def test_thread_counts():
    from transcriber import cpuinfo
    assert 1 <= cpuinfo.physical_cores() <= 256
    assert cpuinfo.auto_threads(0) == min(8, max(2, cpuinfo.physical_cores()))
    assert cpuinfo.auto_threads(12) == 12 and cpuinfo.auto_threads(12, background=True) == 6
    assert cpuinfo.auto_threads(0, background=True) >= 2


def test_llm_recommendation_and_free_choice(monkeypatch):
    from transcriber import llm
    from transcriber.config import Settings
    for mb, expect in ((12288, "qwen3:8b"), (8192, "qwen3:8b"), (6144, "qwen3:4b-instruct"), (4096, "qwen3:4b-instruct"), (2048, "qwen2.5:1.5b-instruct"), (0, "qwen2.5:1.5b-instruct")):
        monkeypatch.setattr(llm, "_gpu_cache", ("Test GPU" if mb else "", mb))
        assert llm.recommend_llm()[0] == expect, (mb, llm.recommend_llm())
    for board_mb, expect in ((7546, "qwen2.5:1.5b-instruct"), (3800, "qwen2.5:1.5b-instruct"), (15600, "qwen3:4b-instruct"),
                             (31000, "qwen3:8b"), (62000, "qwen3:8b")):                # Jetsons: shared memory (8 GB Orin Nano, 4 GB, 16 GB NX, 32 / 64 GB AGX)
        monkeypatch.setattr(llm, "jetson_info", lambda b=board_mb: ("NVIDIA Jetson Test", b))
        assert llm.recommend_llm()[0] == expect, (board_mb, llm.recommend_llm())
    monkeypatch.setattr(llm, "jetson_info", lambda: ("", 0))
    s = Settings(); s.save = lambda: None
    m = llm.LLM(s)
    monkeypatch.setattr(llm, "_gpu_cache", ("Test GPU", 8192))
    assert s.llm_model == "" and m.model == "qwen3:8b"             # new installs: automatic
    s.llm_model = "mistral:7b-instruct"; assert m.model == "mistral:7b-instruct"           # any model the user types is used as typed
    s.llm_model = "  llama3.2:3b "; assert m.model == "llama3.2:3b"
    assert all(name for name, _d in llm.MODEL_CHOICES)


def test_asr_recovers_a_piece_the_model_cut_short():
    """The speech model sometimes stops after the first sentence of a piece; the decoder must notice that clear speech has no words and re-decode."""
    import threading
    import numpy as np
    from transcriber.asr import ASR, SAMPLE_RATE

    class Res:
        def __init__(self, toks, times): self.tokens, self.timestamps, self.text = toks, times, "".join(toks).strip()

    class FakeModel:
        calls = []
        def with_timestamps(self): return self
        def recognize(self, y, sample_rate=16000):
            padded = float(np.abs(y[:200]).max()) < 0.05 and float(np.abs(y[:200]).max()) > 0          # (the 0.25 s of room noise in front)
            FakeModel.calls.append("noise-pad" if padded else "no-pad")
            n = 2 if padded else 24                                           # with noise padding it "gives up" after 2 words; without, it hears all
            return Res([f" w{i}" for i in range(n)], [0.5 + i * 0.9 for i in range(n)])

    asr = ASR.__new__(ASR); asr._model = FakeModel(); asr._lock = threading.Lock()
    rng = np.random.default_rng(0)
    speech = (rng.normal(0, 0.1, 22 * SAMPLE_RATE)).astype(np.float32)                 # 22 s of loud "speech"
    text, words = asr._decode(speech, timed=True)
    assert len(words) == 24 and FakeModel.calls[:2] == ["noise-pad", "no-pad"]         # re-decoded, kept the complete result
    # a complete result is left alone (no second decode)
    FakeModel.calls.clear()
    class Full(FakeModel):
        def recognize(self, y, sample_rate=16000):
            FakeModel.calls.append("x"); return Res([f" w{i}" for i in range(60)], [0.3 + i * 0.35 for i in range(60)])
    asr._model = Full()
    assert len(asr._decode(speech, timed=True)[1]) == 60 and FakeModel.calls == ["x"]
    # short pieces (dictation) are never second-guessed
    FakeModel.calls.clear(); asr._model = FakeModel()
    asr._decode(speech[:3 * SAMPLE_RATE]); assert len(FakeModel.calls) == 1
    # silence is not "speech without words"
    assert asr._unexplained_speech(np.zeros(20 * SAMPLE_RATE, dtype=np.float32), []) == 0.0
    parts = asr._split_at_pauses(np.concatenate([speech[:3 * SAMPLE_RATE], np.zeros(SAMPLE_RATE, dtype=np.float32), speech[:3 * SAMPLE_RATE]]))
    assert len(parts) == 2


def test_meeting_notes_cover_the_whole_transcript_even_when_an_answer_is_cut_off_or_copied():
    from types import SimpleNamespace
    from transcriber import notes
    calls = []

    def generate_full(system, user, max_tokens, temperature=0.2, *a, **k):
        calls.append((system, user))
        if system.startswith(notes.SYS_SECTION[:30]):                  # the bullet step
            lines = [ln for ln in user.splitlines() if ln.strip()]
            if len(lines) > 4:
                return "- " + lines[0][:40], True                      # a long piece: the answer is cut off
            if "IMPORTANT" not in system and len(calls) % 3 == 0:
                return "\n".join("- " + ln for ln in lines), False     # sometimes copies the transcript instead of summarising
            return "\n".join(f"- summary of {ln[:10]}" for ln in lines), False
        return "## Summary\nok\n## Key points\n- all", False

    llm = SimpleNamespace(s=SimpleNamespace(llm_enabled=True, notes_prompt_bullets="", notes_prompt_merge="", notes_prompt_summary=""),
                          available=lambda: True, generate_full=generate_full, last_error="")
    tr = "\n".join(f"[00:{m:02d}:00] Speaker 1: line number {m} " + "and some more words of the conversation " * 3 for m in range(16))
    md = notes.make_notes(llm, tr)
    for m in range(16):
        assert f"summary of [00:{m:02d}:00]" in md, m                  # every line of the transcript is covered
    assert notes.looks_copied("- [00:00:01] a\n- [00:00:02] b\n- [00:00:03] c", "x" * 400)
    assert not notes.looks_copied("- They discussed the budget.\n- Sam will send it.", "x" * 400)


def test_notes_are_also_saved_as_a_pdf(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from transcriber import notes
    md = "# Meeting notes\n\n## Summary\nWe planned the launch.\n\n## Action items\n- Sam: send the budget (Friday)\n"
    out = tmp_path / "notes.pdf"
    assert notes.save_pdf(md, out) and out.read_bytes()[:4] == b"%PDF" and out.stat().st_size > 1000


# ---- v1.2: a recording loses no audio while the program is busy
def test_recording_loses_no_audio_while_the_program_is_busy(tmp_path, monkeypatch):
    """Microphone audio used to wait behind the audio loop and was thrown away when that queue filled.  Now the microphone hands it
    straight to the recording's own recorder thread."""
    import queue
    import threading
    import time
    import wave
    from types import SimpleNamespace
    from transcriber import transcribe as tr
    from transcriber.engine import Engine
    monkeypatch.setattr(tr, "TRANSCRIPTS_DIR", tmp_path)

    class SlowASR:
        def transcribe_words(self, a):
            time.sleep(0.05)
            return "piece", [(0.0, "piece")]
    t = tr.Transcriber(SlowASR(), lambda k, v: None, keep_audio=True, max_minutes=0)
    e = SimpleNamespace(transcriber=t, _q=queue.Queue(maxsize=10))           # the audio loop is stuck: its queue is (nearly) full
    folder = t.start("busy")
    n = int(65 * 16000 / 512)
    feeder = threading.Thread(target=lambda: [Engine._on_block(e, np.full(512, (i % 7) / 100, np.float32)) for i in range(n)])
    feeder.start(); feeder.join()
    assert e.dropped_blocks == n - 10                                       # the loop's own queue overflowed...
    t.stop()
    with wave.open(str(folder / "recording.wav")) as w:
        frames = w.getnframes()
        a = np.frombuffer(w.readframes(frames), np.int16)
    assert frames == n * 512                                                 # ...but the recording has every block, in order
    assert np.array_equal(a[::512][:14], (np.array([i % 7 for i in range(14)]) / 100 * 32767).astype(np.int16))


# ---- v1.2: speaker segmentation runs the network itself (sherpa-onnx's all-in-one call froze the program for seconds at a time)
def _network_output(length_s, turns):
    """What the segmentation network would say for a recording with these turns [(start s, end s, voice)]: windows of 10 s every second,
    each window numbering its voices in its own order (as the real network does)."""
    from transcriber import sherpa_diar as sd
    n = int(length_s * sd.RATE)
    starts = list(range(0, max(0, n - sd.WINDOW) + sd.STEP, sd.STEP))
    frames = 589
    act = np.zeros((len(starts), frames, 3), dtype=bool)
    for w, s in enumerate(starts):
        t = (s + np.arange(frames) * sd.FRAME_SHIFT + sd.FIELD // 2) / sd.RATE
        order = {}                                                           # the window's own voice numbers: first heard = 0
        for a, b, v in sorted(turns):
            on = (t >= a) & (t < b)
            if on.any():
                act[w, on, order.setdefault(v, len(order) % 3)] = True
    return starts, act, n


def test_speaker_turns_are_found_and_followed_across_the_networks_windows():
    from transcriber import sherpa_diar as sd
    turns = [(1.0, 9.0, "A"), (9.0, 16.0, "B"), (17.0, 31.0, "A"), (31.5, 34.0, "B"), (45.0, 52.0, "B")]
    starts, act, n = _network_output(60, turns)
    segs = sd.to_segments(starts, act, n)
    got = [(round(a), round(b)) for a, b, _v in segs]
    assert got == [(1, 9), (9, 16), (17, 31), (31, 34), (45, 52)]            # every turn, at the right time, none split at a window edge
    v = [s[2] for s in segs]
    assert v[0] == v[2] and v[0] != v[1] and v[3] != v[2]                     # A, back within 10 s, keeps its number; B differs from A
    # (B's second turn comes after 15 s of silence - longer than a window - so it may get a new number: the voiceprints decide who it is)
    assert sd.to_segments(*_network_output(30, [])) == []                    # nobody speaking: nothing
    assert sd.to_segments([], np.zeros((0, 589, 3), bool), 0) == []


def test_speaker_segmentation_drops_blips_and_joins_short_pauses():
    from transcriber import sherpa_diar as sd
    starts, act, n = _network_output(30, [(2.0, 6.0, "A"), (6.3, 10.0, "A"), (20.0, 20.15, "B")])
    segs = sd.to_segments(starts, act, n)
    assert [(round(a), round(b)) for a, b, _v in segs] == [(2, 10)]          # a 0.3 s pause is joined; a 0.15 s blip is dropped


def test_speaker_segmentation_needs_no_sherpa_onnx():
    import pathlib
    pkg = pathlib.Path(__file__).resolve().parent.parent
    assert "import sherpa_onnx" not in (pkg / "transcriber" / "sherpa_diar.py").read_text("utf-8")
    assert "sherpa-onnx" not in (pkg / "requirements.txt").read_text("utf-8")


class _FakeLoop:
    """A stand-in for the computer's-sound capture: `data` is what the PC played, made available up to `written`."""
    def __init__(self, data):
        import numpy as np
        self.data, self.written, self.running, self.level = np.asarray(data, np.float32), 0, True, 0.0
    def start(self): pass
    def stop(self): self.running = False
    def now_index(self): return 0
    def range(self, a, b):
        import numpy as np
        out = np.zeros(b - a, np.float32)
        hi = min(b, self.written, len(self.data))
        if hi > a:
            out[:hi - a] = self.data[a:hi]
        return out


def test_the_computers_sound_is_mixed_in_at_the_same_moment(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from transcriber.pcmix import PcMixer
    pc = np.zeros(16000 * 4, np.float32); pc[16000:32000] = 0.2                    # the other person talks from 1 s to 2 s
    loop = _FakeLoop(pc)
    aec = SimpleNamespace(loop=loop, process=lambda m: m, _origin=None)
    t = [0.0]
    mx = PcMixer(SimpleNamespace(echo_strength=0.5), aec=aec, clock=lambda: t[0])
    out = []
    for i in range(int(4 * 16000 / 512)):                                          # 4 s of microphone; you talk from 2.5 s
        mic = np.full(512, 0.05 if i * 512 >= 40000 else 0.0, np.float32)
        out += mx.push(mic)
        assert len(out) * 512 <= loop.written + 512                                # never mixed before the PC's sound for that moment is there
        loop.written += 512 if i % 3 else 0                                        # (the capture runs a little behind)
        t[0] += 0.032
    out += mx.flush()
    a = np.concatenate(out)
    assert len(a) == int(4 * 16000 / 512) * 512                                    # every microphone sample, in order
    assert a[20000:30000].mean() > 0.05 and abs(a[2000:10000]).max() < 1e-6        # the call side is in the mix at the right time
    assert a[45000:60000].mean() > 0.02                                            # ...and you are too
    mx.save(tmp_path)
    src = np.load(tmp_path / "sources.npz")
    assert src["pc"][5] > src["mic"][5] and src["mic"][13] > src["pc"][13]          # who was loud when: 1.25 s the call, 3.25 s you


def test_you_are_the_speaker_heard_through_your_microphone():
    import numpy as np
    from transcriber import diarize
    res = {"speakers": {"1": "You", "2": "Speaker 2"},                              # the voice profile guessed wrong (picked the caller)
           "turns": [{"t": 0.0, "spk": 1, "text": "hello how are you doing"}, {"t": 4.0, "spk": 2, "text": "fine thanks and you"},
                     {"t": 8.0, "spk": 1, "text": "good to hear"}]}
    mic = np.zeros(48); pc = np.zeros(48)
    pc[0:16] = 0.1; pc[32:40] = 0.1; mic[16:32] = 0.1                                # speaker 1 came through the computer, speaker 2 the mic
    out = diarize.you_by_source(res, mic, pc, 0.25)
    assert out["speakers"] == {"1": "Speaker 1", "2": "You"}
    assert diarize.you_by_source(res, mic, np.zeros(48), 0.25) is res             # nothing from the computer: not a call, unchanged


def test_a_recording_with_the_computers_sound_has_all_the_audio(tmp_path, monkeypatch):
    import time, wave
    import numpy as np
    from types import SimpleNamespace
    from transcriber import transcribe as tr
    from transcriber.pcmix import PcMixer
    monkeypatch.setattr(tr, "TRANSCRIPTS_DIR", tmp_path)

    class ASR:
        def transcribe_words(self, a): return "x", [(0.0, "x")]
    loop = _FakeLoop(np.full(16000 * 10, 0.1, np.float32))
    t = tr.Transcriber(ASR(), lambda k, v: None, keep_audio=True, max_minutes=0)
    t.mixer_factory = lambda: PcMixer(SimpleNamespace(echo_strength=0.5), aec=SimpleNamespace(loop=loop, process=lambda m: m, _origin=None))
    folder = t.start("call")
    n = int(5 * 16000 / 512)
    for _ in range(n):
        t.feed(np.full(512, 0.02, np.float32)); loop.written += 512
    t.stop()
    with wave.open(str(folder / "recording.wav")) as w:
        assert w.getnframes() == n * 512
    assert (folder / "sources.npz").exists()

def test_linux_records_the_computers_sound_through_the_speaker_monitor(monkeypatch):
    """Linux: parec records the default output's monitor as 16 kHz mono floats, which land in the loopback store in order."""
    import io, sys, time
    import numpy as np
    from transcriber import aec
    sound = np.linspace(-0.5, 0.5, 16000).astype("<f4")
    calls = []

    class Proc:
        def __init__(self, cmd, **k):
            calls.append(cmd); self.stdout = io.BufferedReader(io.BytesIO(sound.tobytes()))
        def kill(self): pass
        def wait(self, t=None): return 0
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(aec.shutil, "which", lambda name: "/usr/bin/parec")
    monkeypatch.setattr(aec.subprocess, "Popen", Proc)
    lb = aec.Loopback()
    lb.start()
    t0 = time.time()
    while lb.written < len(sound) and time.time() - t0 < 5:
        time.sleep(0.01)
    lb.stop()
    assert "--device=@DEFAULT_MONITOR@" in calls[0] and "--rate=16000" in calls[0]
    got = lb.range(lb.written - len(sound), lb.written)
    assert np.allclose(got, sound)


def test_linux_without_parec_just_records_the_microphone(monkeypatch):
    import sys, time
    from transcriber import aec
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(aec.shutil, "which", lambda name: None)
    lb = aec.Loopback()
    lb.start(); time.sleep(0.1)
    assert not lb.running and "pulseaudio-utils" in lb.error


def test_recordings_go_to_the_folder_chosen_in_settings_or_the_default_if_it_is_not_there(tmp_path, monkeypatch):
    from transcriber import transcribe as tr
    default, chosen = tmp_path / "default", tmp_path / "OneDrive" / "Transcripts"
    monkeypatch.setattr(tr, "TRANSCRIPTS_DIR", default)
    (tmp_path / "OneDrive").mkdir()
    events = []
    t = tr.Transcriber(object(), lambda k, v: events.append((k, v)))
    t.save_to = str(chosen)
    assert t._new_folder("a").parent == chosen and not events                     # (the last folder is made if needed)
    t.save_to = str(tmp_path / "USB stick that isn't plugged in" / "Transcripts")
    assert t._new_folder("b").parent == default                                    # never lost: the default folder instead ...
    assert events and events[0][0] == "status" and "Couldn't save to" in events[0][1]  # ... and it says so
    assert not (tmp_path / "USB stick that isn't plugged in").exists()               # (a missing drive isn't made up)
    t.save_to = ""
    assert t._new_folder("c").parent == default


def _finished_recording(folder):
    folder.mkdir()
    for name in ("recording.wav", "transcript.txt", "transcript_speakers.txt", "words.json", "turns.json"):
        (folder / name).write_text("x", "utf-8")
    return folder


@pytest.mark.parametrize("keep_audio, keep_transcript, notes_ok, left", [
    (True, True, True, {"recording.wav", "transcript.txt", "transcript_speakers.txt", "words.json", "turns.json", "notes.md"}),
    (False, True, True, {"transcript.txt", "transcript_speakers.txt", "words.json", "turns.json", "notes.md"}),
    (False, False, True, {"notes.md"}),
    (False, False, False, {"transcript.txt", "transcript_speakers.txt", "words.json", "turns.json"}),   # no notes: the transcript stays
])
def test_keep_after_each_recording(tmp_path, keep_audio, keep_transcript, notes_ok, left):
    from transcriber.config import Settings
    from transcriber.engine import Engine
    s = Settings(); s.transcribe_label_speakers = False; s.transcribe_auto_notes = s.llm_enabled = True
    s.transcribe_keep_audio, s.transcribe_keep_transcript = keep_audio, keep_transcript
    events = []
    eng = Engine(s, lambda k, v: events.append((k, v)))
    folder = _finished_recording(tmp_path / "rec")

    def make_notes(f):
        if notes_ok:
            (f / "notes.md").write_text("# notes", "utf-8")
        return notes_ok
    eng.make_notes = make_notes
    eng._after_transcription(folder)
    assert {f.name for f in folder.iterdir()} == left
    if not notes_ok:
        assert any("transcript was kept" in str(v) for _k, v in events)


def test_a_jetson_uses_at_most_4_threads_and_2_in_the_background(monkeypatch):
    from transcriber import cpuinfo
    monkeypatch.setattr(cpuinfo, "_jetson", True)
    monkeypatch.setattr(cpuinfo, "_cache", 6)                      # an Orin Nano: 6 cores
    assert cpuinfo.auto_threads(0) == 4 and cpuinfo.auto_threads(0, background=True) == 2
    assert cpuinfo.auto_threads(6) == 6                            # a number set by hand still wins
    monkeypatch.setattr(cpuinfo, "_jetson", False)
    assert cpuinfo.auto_threads(0) == 6


def test_temperature_log_reads_the_zones_and_writes_one_line_a_minute(tmp_path, monkeypatch):
    from transcriber import thermal
    root = tmp_path / "sys"
    for i, (name, milli) in enumerate([("cpu-thermal", 71500), ("gpu-thermal", 69000), ("tj-thermal", 73250), ("bogus", 999999)]):
        z = root / "class" / "thermal" / f"thermal_zone{i}"
        z.mkdir(parents=True); (z / "type").write_text(name + "\n"); (z / "temp").write_text(f"{milli}\n")
    for c, cur in ((0, 1510400), (1, 729600)):
        f = root / "devices" / "system" / "cpu" / f"cpu{c}" / "cpufreq"
        f.mkdir(parents=True); (f / "scaling_cur_freq").write_text(f"{cur}\n"); (f / "scaling_max_freq").write_text("1728000\n")
    g = root / "class" / "devfreq" / "17000000.gpu"
    g.mkdir(parents=True); (g / "cur_freq").write_text("306000000\n")
    s = thermal.sample(str(root))
    assert (s["hottest_c"], s["cpu_c"], s["gpu_c"]) == (73.25, 71.5, 69.0)        # the impossible 999.999 C sensor is ignored
    assert (s["cpu_mhz"], s["cpu_max_mhz"], s["gpu_mhz"]) == (1120, 1728, 306)

    out = tmp_path / "thermal.csv"
    state = ["", ""]
    log = thermal.ThermalLog(out, lambda: tuple(state))
    s["load_1min"] = None                                            # (the real machine's load: not part of the check)
    monkeypatch.setattr(thermal, "sample", lambda: s)
    assert not log.tick() and not out.exists()                       # nothing running: nothing written
    state[:] = ["recording", "2026-12-04 10-00"]
    assert log.tick() and log.tick()
    lines = out.read_text().splitlines()
    assert lines[0] == thermal.HEADER.strip() and len(lines) == 3
    assert lines[1].split(",")[1:] == ["recording", "2026-12-04 10-00", "73.2", "71.5", "69.0", "1120", "1728", "306", ""]


def test_your_voice_and_the_computers_sound_are_merged_phrase_by_phrase_and_echo_is_dropped():
    from transcriber.transcribe import merge_tracks, MIC, PC
    mic = [(1.0, "Hold"), (1.3, "on,"), (1.6, "is"), (1.9, "this"), (2.2, "working?"),
           (5.2, "great"), (5.5, "video")]                                        # (this one repeats the speakers a moment later: echo)
    pc = [(0.5, "The"), (0.8, "car"), (1.1, "has"), (1.4, "four"), (1.7, "hundred"), (2.0, "horsepower."),
          (5.0, "Great"), (5.3, "video.")]
    text, words, src = merge_tracks(mic, pc)
    assert text == "The car has four hundred horsepower. Hold on, is this working? Great video."
    assert src == [PC] * 6 + [MIC] * 5 + [PC] * 2
    assert [t for t, _w in words] == [0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 1.0, 1.3, 1.6, 1.9, 2.2, 5.0, 5.3]


def test_talking_over_a_video_is_transcribed_from_the_microphone_on_its_own(tmp_path, monkeypatch):
    import json
    import numpy as np
    from types import SimpleNamespace
    from transcriber import transcribe as tr
    from transcriber.pcmix import PcMixer
    monkeypatch.setattr(tr, "TRANSCRIPTS_DIR", tmp_path)

    class ASR:                                                                     # the microphone is positive, the computer negative:
        def __init__(self): self.calls = []                                         # the mix of the two is about zero
        def transcribe_words(self, a):
            m = float(np.mean(a)); self.calls.append(m)
            if m > 0.01: return "me talking.", [(0.2, "me"), (0.5, "talking.")]
            if m < -0.01: return "the video.", [(0.1, "the"), (0.4, "video.")]
            return "mush", [(0.0, "mush")]
    asr = ASR()
    loop = _FakeLoop(np.full(16000 * 10, -0.05, np.float32))
    t = tr.Transcriber(asr, lambda k, v: None, keep_audio=True, max_minutes=0)
    t.mixer_factory = lambda: PcMixer(SimpleNamespace(echo_strength=0.5), aec=SimpleNamespace(loop=loop, process=lambda m: m, _origin=None))
    folder = t.start("call")
    for _ in range(int(5 * 16000 / 512)):
        t.feed(np.full(512, 0.05, np.float32)); loop.written += 512
    t.stop()
    for _ in range(100):
        if (folder / "words.json").exists():
            break
        import time; time.sleep(0.05)
    text = (folder / "transcript.txt").read_text("utf-8")
    assert "the video. me talking." in text and "mush" not in text
    data = json.loads((folder / "words.json").read_text("utf-8"))
    assert data["src"] == [1, 1, 0, 0] and [w for _t, w in data["words"]] == ["the", "video.", "me", "talking."]
    assert len(asr.calls) == 2                                                     # two passes, one per side


def test_a_recogniser_that_falls_behind_goes_back_to_the_mix_and_a_silent_side_costs_nothing(tmp_path):
    import numpy as np
    from transcriber import transcribe as tr

    class ASR:
        def __init__(self): self.n = 0
        def transcribe_words(self, a):
            self.n += 1
            return "w", [(0.0, "w")]
    asr = ASR()
    t = tr.Transcriber(asr, lambda k, v: None)
    s = tr._Session(tmp_path, None, None)
    loud, quiet = np.full(16000, 0.05, np.float32), np.zeros(16000, np.float32)
    t._recognise(s, loud, 0, (loud, quiet))                                        # the computer is silent: one pass, microphone
    assert asr.n == 1 and s.word_src == [tr.MIC]
    t._recognise(s, loud, 0, (loud, loud))                                         # both talk: two passes
    assert asr.n == 3 and s.split_pieces == 1
    for _ in range(tr.BEHIND + 1):
        s.q.put(None)                                                              # pieces piling up: back to one pass on the mix
    t._recognise(s, loud, 0, (loud, loud))
    assert asr.n == 4 and s.mixed_pieces == 1 and s.word_src[-1] == tr.MIXED


def test_words_talked_over_keep_the_speaker_of_their_own_side():
    from transcriber import diarize as dz
    words = [(0.0, "a"), (1.0, "b"), (5.0, "c"), (5.2, "d"), (9.0, "e")]
    src = [0, 0, 1, 0, 1]                                                          # "d" (you) was said while the video ("c") talked
    spk = [1, 1, 2, 2, 2]                                                          # ...so the mix gave it the video's speaker
    assert dz.fix_overlaps(words, spk, src) == [1, 1, 2, 1, 2]
    assert dz.fix_overlaps(words, spk, None) == spk
