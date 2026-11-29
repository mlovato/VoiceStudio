"""POST /generate with `seeds`: several takes of one line, one per seed, in one request.

A client choosing the best of several seeds of a line (a narrator's takes) asked for them one
request at a time, each repeating the same preparation. With `seeds` the route prepares once and
answers a zip holding each seed's take as "<seed>.wav", every take finished as a plain request
with that seed finishes it (effect chain, watermark, WAV, history row). An engine that makes
several seeds' takes at once (``generate_takes``, mlx-audio's VoxCPM2) is called once; any other
is called once per seed.

The engine layer is stubbed (no real model loads), as in test_generate_engine.py.
"""
import io
import os
import wave
import zipfile

os.environ.setdefault("OMNIVOICE_MODEL", "test")
os.environ.setdefault("OMNIVOICE_DISABLE_FILE_LOG", "1")

import importlib

import pytest
import torch


def _tts_mod():
    return importlib.import_module("services.tts_backend")


def _tone(seed, length=2400):
    """A take its seed alone decides: a different tone and length for each seed (a seed the
    route draws itself is up to 2**31, so only its last two digits set the length)."""
    t = torch.arange(length + 10 * (seed % 100), dtype=torch.float32) / 24000
    return (0.2 * torch.sin(2 * torch.pi * (200 + seed % 100) * t)).unsqueeze(0)


def _make_fake_engine(*, makes_takes=False):
    class _FakeEngine(_tts_mod().TTSBackend):
        id = "fake-takes"
        display_name = "Fake Engine (takes test)"
        supports_generation_seed = True
        gpu_compat = ("cpu",)
        calls: list = []

        @property
        def sample_rate(self) -> int:
            return 24000

        @property
        def supported_languages(self) -> list[str]:
            return ["multi"]

        @classmethod
        def is_available(cls):
            return True, "ready"

        def generate(self, text, **kw) -> torch.Tensor:
            type(self).calls.append(("generate", text, kw))
            return _tone(kw["seed"])

    if makes_takes:
        def generate_takes(self, text, seeds, **kw):
            type(self).calls.append(("generate_takes", text, list(seeds)))
            return [_tone(seed) for seed in seeds]
        _FakeEngine.generate_takes = generate_takes
    return _FakeEngine


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    from main import app

    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture(autouse=True)
def unmarked(monkeypatch):
    """No AudioSeal: on the CPU it takes minutes over a tone, and every take is marked alike."""
    async def passthrough(audio, sample_rate, **kw):
        return audio
    monkeypatch.setattr("services.watermark.mark_synthetic_async", passthrough)


@pytest.fixture()
def engine(monkeypatch):
    def install(**kind):
        fake = _make_fake_engine(**kind)
        monkeypatch.setitem(_tts_mod()._REGISTRY, "fake-takes", fake)
        return fake
    return install


def _post(client, **fields):
    data = {"text": "Una battuta del narratore.", "engine": "fake-takes",
            "effect_preset": "raw", **fields}
    return client.post("/generate", data=data)


def _takes(res):
    with zipfile.ZipFile(io.BytesIO(res.content)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _frames(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as take:
        return take.getnframes()


def test_seeds_answer_a_zip_of_one_take_per_seed(client, engine):
    engine()
    res = _post(client, seeds="7,8,9")
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "application/zip"
    assert res.headers["x-seeds"] == "7,8,9"
    takes = _takes(res)
    assert list(takes) == ["7.wav", "8.wav", "9.wav"]
    assert [_frames(take) for take in takes.values()] == [2470, 2480, 2490]


def test_an_engine_without_takes_is_called_once_a_seed(client, engine):
    fake = engine()
    _post(client, seeds="7,8")
    assert [(kind, kw["seed"]) for kind, _, kw in fake.calls] == [("generate", 7),
                                                                  ("generate", 8)]


def test_an_engine_making_takes_is_called_once_for_them_all(client, engine):
    fake = engine(makes_takes=True)
    res = _post(client, seeds="7,8,9")
    assert res.status_code == 200, res.text
    assert fake.calls == [("generate_takes", "Una battuta del narratore.", [7, 8, 9])]
    assert [_frames(take) for take in _takes(res).values()] == [2470, 2480, 2490]


def test_each_take_is_the_one_its_seed_alone_gives(client, engine):
    engine(makes_takes=True)
    takes = _takes(_post(client, seeds="7,8"))
    for seed in (7, 8):
        alone = _post(client, seed=str(seed))
        assert alone.headers["content-type"] == "audio/wav"
        assert takes[f"{seed}.wav"] == alone.content


def test_each_take_is_kept_in_the_history_with_its_seed(client, engine):
    engine(makes_takes=True)
    res = _post(client, seeds="11,12")
    from core.db import db_conn
    ids = res.headers["x-audio-ids"].split(",")
    with db_conn() as conn:
        rows = dict(conn.execute(
            f"SELECT id, seed FROM generation_history WHERE id IN ({','.join('?' * len(ids))})",
            ids).fetchall())
    assert [rows[audio_id] for audio_id in ids] == [11, 12]


def test_seeds_win_over_a_seed_sent_with_them(client, engine):
    engine()
    res = _post(client, seed="7", seeds="7,8")
    assert list(_takes(res)) == ["7.wav", "8.wav"]


@pytest.mark.parametrize("seeds", ["7,x", ",", "7,7", ",".join(map(str, range(33)))])
def test_seeds_that_are_not_distinct_whole_numbers_are_refused(client, engine, seeds):
    fake = engine()
    res = _post(client, seeds=seeds)
    assert res.status_code == 400
    assert "seeds" in res.json()["detail"]
    assert not fake.calls


def test_seeds_are_not_streamed(client, engine):
    fake = engine()
    res = _post(client, seeds="7,8", stream="true")
    assert res.status_code == 400
    assert "stream" in res.json()["detail"]
    assert not fake.calls


def test_seeds_are_not_reviewed(client, engine):
    fake = engine()
    res = _post(client, seeds="7,8", verify_speech="true")
    assert res.status_code == 400
    assert "verify_speech" in res.json()["detail"]
    assert not fake.calls


def test_text_with_a_pause_is_made_once_a_seed(client, engine):
    fake = engine(makes_takes=True)
    res = _post(client, text="Una battuta. [pause 200ms] Un'altra.", seeds="7,8")
    assert res.status_code == 200, res.text
    assert {kind for kind, *_ in fake.calls} == {"generate"}


@pytest.mark.parametrize("seeds, made_alone", [([7, 9], [8]), ([7, 8], [])])
def test_an_empty_take_is_retried_with_the_next_seed_as_alone(engine, seeds, made_alone):
    """The next seed's take, made alone unless it is already in the batch."""
    from api.routers.generation import _run_backend_inference

    fake = engine(makes_takes=True)
    fake.generate_takes = lambda self, text, seeds, **kw: [
        torch.zeros(1, 0) if seed == 7 else _tone(seed) for seed in seeds]
    takes = _run_backend_inference(
        fake(), "Una battuta.", None, "clip.wav", None, None, None, None, None, 1.0,
        None, None, 7, "raw", seeds=seeds)
    assert [take.shape[-1] for take in takes] == [2480, 2400 + 10 * seeds[1]]
    assert [kw["seed"] for _, _, kw in fake.calls] == made_alone


def test_mlx_audio_makes_takes_one_generation_at_a_time():
    from services.model_manager import GpuPoolBusyError

    backend = _tts_mod().MLXAudioBackend.__new__(_tts_mod().MLXAudioBackend)
    with backend._generating(), pytest.raises(GpuPoolBusyError):
        backend.generate_takes("Una battuta.", [7, 8])


def test_mlx_audio_batches_only_a_voxcpm2_cloning_a_clip():
    from services import voxcpm2_takes
    from mlx_audio.tts.models.voxcpm2.voxcpm2 import Model

    voxcpm2 = Model.__new__(Model)  # no weights: only its class is asked
    clone = {"text": "x", "ref_audio": "clip.wav", "speed": 1.0}
    assert voxcpm2_takes.batches(voxcpm2, clone)
    assert not voxcpm2_takes.batches(voxcpm2, {"text": "x"})
    assert not voxcpm2_takes.batches(voxcpm2, {**clone, "instruct": "calm"})
    assert not voxcpm2_takes.batches(voxcpm2, {**clone, "prompt_audio": "p.wav",
                                               "prompt_text": "p"})
    assert not voxcpm2_takes.batches(object(), clone)


@pytest.mark.skipif(not os.environ.get("VOXCPM2_TAKES_CLIP"), reason=(
    "needs VoxCPM2's weights and the GPU: VOXCPM2_TAKES_CLIP=<a reference clip>"))
def test_a_batch_of_one_seed_is_its_one_seed_take_bit_for_bit():
    """The batched path is generate's reference cloning rebuilt: alone, a seed's take is the
    very take generate gives it; with others it differs only by bf16 rounding."""
    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load_model
    from services import voxcpm2_takes

    model = load_model(os.environ.get("VOXCPM2_TAKES_MODEL", "mlx-community/VoxCPM2-8bit"))
    clip, text = os.environ["VOXCPM2_TAKES_CLIP"], "Una battuta del narratore, per la prova."
    mx.random.seed(7)
    alone = np.asarray(list(model.generate(text=text, ref_audio=clip))[0].audio)
    [batch_of_one] = voxcpm2_takes.takes(model, [7], text=text, ref_audio=clip)
    assert np.array_equal(np.asarray(batch_of_one.audio), alone)
    takes = voxcpm2_takes.takes(model, [7, 8, 9], text=text, ref_audio=clip)
    assert [take.sample_rate for take in takes] == [model.sample_rate] * 3
