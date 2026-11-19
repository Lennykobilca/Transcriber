"""The notes AI's Ollama: Transcriber's own copy (Windows), a laptop's sleeping NVIDIA chip, an installed Ollama that runs on the processor.
Nothing is downloaded or started in these tests."""
import subprocess
from types import SimpleNamespace

import pytest

from transcriber import ollama_local as o
from transcriber.config import Settings
from transcriber.llm import LLM


@pytest.fixture()
def windows(monkeypatch):
    """Transcriber's own copy is a Windows thing: let these tests run the Windows path everywhere."""
    monkeypatch.setattr(o, "SUPPORTED", True)


# ---- one-click AI setup: a PC without Ollama gets Transcriber's own copy
def test_ai_setup_downloads_transcribers_own_ollama_when_the_pc_has_none(monkeypatch, windows):
    llm = LLM(Settings())
    monkeypatch.setattr(LLM, "find_ollama", staticmethod(lambda: None))
    monkeypatch.setattr(LLM, "server_up", lambda self: False)
    state = {"installed": False}
    monkeypatch.setattr(o, "is_installed", lambda: state["installed"])
    monkeypatch.setattr(o, "missing_gpu_runner", lambda: "")
    asked = []

    def fake_install(progress, cancel):
        asked.append(cancel)
        raise RuntimeError("no internet")
    monkeypatch.setattr(o, "install", fake_install)
    assert llm.needs_download()
    ok, msg = llm.setup()
    assert not ok and asked and "Couldn't download the AI engine: no internet" in msg

    def cancelled(progress, cancel):
        raise RuntimeError("cancelled")
    monkeypatch.setattr(o, "install", cancelled)
    ok, msg = llm.setup()
    assert not ok and msg.startswith("Setup cancelled")

    # installed: it is started privately and used from then on (the Settings address stays as it was)
    state["installed"] = True
    monkeypatch.setattr(llm.local, "start", lambda: True)
    assert not llm.needs_download()
    assert llm.ensure_server() and llm.url == o.URL and llm.s.llm_url == "http://localhost:11434"


def test_ai_setup_uses_an_ollama_that_is_already_running(monkeypatch, windows):
    llm = LLM(Settings())
    monkeypatch.setattr(LLM, "server_up", lambda self: True)
    monkeypatch.setattr(o, "is_installed", lambda: True)
    monkeypatch.setattr(o, "external_on_cpu", lambda url: False)
    monkeypatch.setattr(o, "install", lambda *a: (_ for _ in ()).throw(AssertionError("must not download")))
    monkeypatch.setattr(llm.local, "start", lambda: (_ for _ in ()).throw(AssertionError("must not start a second Ollama")))
    assert llm.ensure_server() and llm.url == "http://localhost:11434"


def test_own_copy_has_its_own_folder_and_port_apart_from_voicedecks():
    assert o.PORT not in (11434, 11439) and o.URL.endswith(f":{o.PORT}")
    assert o.DIR.parts[-2:] == ("Transcriber", "ollama") or "TRANSCRIBER_OLLAMA_DIR" in __import__("os").environ


def test_on_linux_the_installer_sets_up_ollama_and_nothing_is_downloaded(monkeypatch):
    monkeypatch.setattr(o, "SUPPORTED", False)
    llm = LLM(Settings())
    monkeypatch.setattr(LLM, "find_ollama", staticmethod(lambda: None))
    monkeypatch.setattr(LLM, "server_up", lambda self: False)
    monkeypatch.setattr(o, "install", lambda *a: (_ for _ in ()).throw(AssertionError("must not download on Linux")))
    assert not o.is_installed() and not llm.needs_download() and not llm.external_on_cpu()
    ok, msg = llm.setup()
    assert not ok and "ollama.com/install.sh" in msg
    if subprocess.__dict__.get("CREATE_NO_WINDOW") is None:
        assert o.NO_WINDOW == 0                       # (Linux refuses any other creationflags: nvidia-smi could never be asked)


def test_ai_engine_download_takes_only_the_graphics_parts_this_pc_needs(monkeypatch):
    files = ["ollama.exe", "lib/ollama/ggml-base.dll", "lib/ollama/GO_LICENSE", "lib/ollama/cuda_v12/ggml-cuda.dll",
             "lib/ollama/cuda_v13/ggml-cuda.dll", "lib/ollama/vulkan/ggml-vulkan.dll", "lib/ollama/rocm/x.dll", "lib/ollama/cuda_v13/"]
    pick = lambda runner: [f for f in files if o.wanted(f, runner)]
    assert pick("cuda_v13") == files[:3] + ["lib/ollama/cuda_v13/ggml-cuda.dll", "lib/ollama/vulkan/ggml-vulkan.dll"]
    assert pick("cuda_v12") == files[:3] + ["lib/ollama/cuda_v12/ggml-cuda.dll", "lib/ollama/vulkan/ggml-vulkan.dll"]
    assert pick("") == files[:3] + ["lib/ollama/vulkan/ggml-vulkan.dll"]                    # no NVIDIA card: processor + Vulkan only
    for out, want in (("616.56, 7.5", "cuda_v13"), ("552.44, 8.6", "cuda_v12"), ("610.10, 6.1", "cuda_v12"), ("", "")):
        monkeypatch.setattr(o.subprocess, "run", lambda *a, _out=out, **k: SimpleNamespace(stdout=_out))
        assert o.nvidia_runner() == want, out


# ---- a laptop's sleeping NVIDIA chip
def test_ai_engine_finds_an_nvidia_chip_that_nvidia_smi_did_not_answer_for(monkeypatch):
    def fake_run(cmd, *a, **k):
        if cmd[0] == "powershell":
            return SimpleNamespace(stdout="Intel(R) UHD Graphics|31.0.101.4502\nNVIDIA GeForce RTX 4060 Laptop GPU|32.0.15.8097\n")
        raise o.subprocess.TimeoutExpired(cmd, 20)                     # the NVIDIA chip is asleep
    monkeypatch.setattr(o.subprocess, "run", fake_run)
    assert o.nvidia_runner() == "cuda_v12"
    assert o.nvidia_driver("32.0.15.8097") == 580.97 and o.nvidia_driver("31.0.101.4502") == 14502 / 100

    def intel_only(cmd, *a, **k):
        if cmd[0] == "powershell":
            return SimpleNamespace(stdout="Intel(R) UHD Graphics|31.0.101.4502\n")
        raise FileNotFoundError(cmd[0])                                # no NVIDIA driver at all
    monkeypatch.setattr(o.subprocess, "run", intel_only)
    assert o.nvidia_runner() == ""                                     # Intel only: Vulkan / the processor


def test_an_ai_engine_set_up_without_its_graphics_part_offers_to_add_it(monkeypatch, tmp_path, windows):
    monkeypatch.setattr(o, "DIR", tmp_path)
    monkeypatch.setattr(o, "is_installed", lambda: True)
    monkeypatch.setattr(o, "nvidia_runner", lambda: "cuda_v13")
    llm = LLM(Settings())
    assert o.missing_gpu_runner() == "cuda_v13" and llm.needs_download() and o.approx_download_mb() == o.APPROX_MB["cuda_v13"] - o.APPROX_MB[""]
    got = []
    monkeypatch.setattr(o, "install", lambda progress, cancel: got.append("install") or (tmp_path / "lib" / "ollama" / "cuda_v13").mkdir(parents=True))
    monkeypatch.setattr(llm, "ensure_server", lambda: False)
    llm.setup()
    assert got == ["install"] and o.gpu_runner_installed() == "cuda_v13" and not o.missing_gpu_runner() and not llm.needs_download()


def test_which_graphics_card_ollama_uses_is_read_from_its_log():
    log = ('time=1 level=INFO source=types.go:131 msg="inference compute" id=GPU-1 library=CUDA variant=v13 compute=8.9 driver=13.0 '
           'name=CUDA0 description="NVIDIA GeForce RTX 4060 Laptop GPU" total="8.0 GiB" available="7.1 GiB"\n'
           'time=2 level=INFO msg="inference compute" id=cpu library=cpu compute="" name=cpu total="31.7 GiB"\n')
    assert o.compute_devices(log) == ["NVIDIA GeForce RTX 4060 Laptop GPU (CUDA, 8.0 GiB)"]


# ---- an installed Ollama that missed a laptop's sleeping NVIDIA chip (runs on the processor) -> Transcriber's own copy, on the card
_EXT_LOG_CPU = ('time=1 level=INFO source=routes.go:2474 msg="server config" env="map[OLLAMA_HOST:http://127.0.0.1:11434]"\n'
                'time=2 level=INFO source=runner.go:60 msg="discovering available GPUs..."\n'
                'time=3 level=INFO source=types.go:50 msg="inference compute" id=cpu library=cpu compute="" name=cpu description=cpu total="31.5 GiB"\n')


def test_an_installed_ollama_that_missed_the_nvidia_card_is_noticed(monkeypatch, tmp_path):
    log = tmp_path / "Ollama" / "server.log"
    log.parent.mkdir()
    log.write_text(_EXT_LOG_CPU, "utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(o, "has_nvidia", lambda: "cuda_v13")
    assert o.external_on_cpu("http://localhost:11434")
    assert not o.external_on_cpu("http://192.168.1.5:11434")              # (another PC's Ollama: not ours to judge)
    log.write_text(_EXT_LOG_CPU + 'time=4 msg="inference compute" id=GPU-1 library=CUDA description="NVIDIA GeForce RTX 4060 Laptop GPU" total="8.0 GiB"\n', "utf-8")
    assert not o.external_on_cpu("http://localhost:11434")               # it found the card
    log.write_text(_EXT_LOG_CPU, "utf-8")
    monkeypatch.setattr(o, "has_nvidia", lambda: "")
    assert not o.external_on_cpu("http://localhost:11434")               # no NVIDIA card: the processor is all there is


def test_transcribers_own_copy_is_used_when_the_installed_ollama_runs_on_the_processor(monkeypatch, tmp_path, windows):
    llm = LLM(Settings())
    monkeypatch.setattr(LLM, "server_up", lambda self: True)
    monkeypatch.setattr(LLM, "find_ollama", staticmethod(lambda: r"C:\Ollama\ollama.exe"))
    monkeypatch.setattr(o, "external_on_cpu", lambda url: True)
    state = {"installed": False}
    monkeypatch.setattr(o, "is_installed", lambda: state["installed"])
    monkeypatch.setattr(o, "missing_gpu_runner", lambda: "")
    assert llm.needs_download()                                           # offered: the download that puts the AI on the card
    monkeypatch.setattr(o, "install", lambda progress, cancel: state.update(installed=True))
    monkeypatch.setattr(llm.local, "start", lambda: True)
    monkeypatch.setattr(llm, "installed_models", lambda: [llm.model])
    monkeypatch.setattr(llm, "warmup", lambda: None)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: "Ready.")
    ok, _msg = llm.setup()
    assert ok and state["installed"] and llm.url == o.URL and not llm.needs_download()
    # it uses the models the installed Ollama already has (no second download of the same model)
    models = tmp_path / ".ollama" / "models"
    (models / "manifests").mkdir(parents=True)
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    monkeypatch.setattr(o.Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(o, "MODELS", tmp_path / "own_models")
    assert o.models_dir() == models


# ---- 8 GB computers and Jetsons: the notes model is in memory only while notes are written
def test_low_memory_means_a_jetson_or_8_gb_or_less(monkeypatch):
    from transcriber import llm as L
    monkeypatch.setattr(L, "jetson_info", lambda: ("NVIDIA Jetson Orin Nano Super", 7546))
    assert L.low_memory()
    monkeypatch.setattr(L, "jetson_info", lambda: ("", 0))
    for mb, low in ((7900, True), (8192, True), (16000, False), (65000, False), (0, False)):
        monkeypatch.setattr(L, "total_memory_mb", lambda mb=mb: mb)
        assert L.low_memory() is low, mb


def _recording_llm(monkeypatch, low):
    s = Settings(); s.llm_enabled = True; s.llm_model = "qwen3:4b-instruct"
    llm = LLM(s)
    llm._low = low
    calls = []

    def post(path, body, timeout):
        calls.append((path, body))
        return {"message": {"content": "- a point"}, "done_reason": "stop"}
    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm, "gpu_share", lambda: None)
    monkeypatch.setattr(o, "is_installed", lambda: False)
    return llm, calls


def test_on_a_low_memory_computer_the_model_is_not_loaded_at_start_and_is_unloaded_after_use(monkeypatch):
    llm, calls = _recording_llm(monkeypatch, low=True)
    llm.warmup()
    assert calls == []                                                             # nothing loaded while you record
    llm.generate("sys", "user")
    assert calls[-1][1]["keep_alive"] == "5m"
    llm.unload()
    assert calls[-1] == ("/api/generate", {"model": "qwen3:4b-instruct", "keep_alive": 0})
    calls.clear(); llm.shutdown()
    assert calls == [("/api/generate", {"model": "qwen3:4b-instruct", "keep_alive": 0})]   # quitting frees it too


def test_on_a_normal_computer_the_model_is_loaded_at_start_and_kept(monkeypatch):
    llm, calls = _recording_llm(monkeypatch, low=False)
    llm.warmup()
    assert calls and calls[0][1]["keep_alive"] == "30m"
    calls.clear(); llm.shutdown()
    assert calls == []


def test_notes_give_the_memory_back_when_they_finish_or_fail(monkeypatch, tmp_path):
    from transcriber import engine as E
    eng = E.Engine(Settings(), lambda k, v: None)
    unloads = []
    eng.llm = SimpleNamespace(low_memory=True, unload=lambda: unloads.append(1))
    (tmp_path / "transcript.txt").write_text("[0:00:01] hello there", "utf-8")
    monkeypatch.setattr(E.notes_mod, "make_notes", lambda *a, **k: "# Notes")
    assert eng._make_notes(tmp_path) and unloads == [1]
    monkeypatch.setattr(E.notes_mod, "make_notes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no model")))
    assert not eng._make_notes(tmp_path) and unloads == [1, 1]
