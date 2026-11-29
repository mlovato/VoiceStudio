"""Several seeds' takes of one line from mlx-audio's VoxCPM2 in one batched generation.

A client choosing the best of several seeds of a line asked VoxCPM2 for them one at a time, each
encoding the reference clip and running the language models, the diffusion decoder and the
audio VAE again for one row. Here the reference clip and the line are prefilled once, the
prefill's KV caches repeated for each seed, and every autoregressive step runs all the seeds'
rows together; each seed's take leaves the batch on its own stop flag and is decoded alone.

Each take is the take ``Model.generate`` gives that seed (reference cloning, ref_audio and
text: mx.random.seed(seed), then generate), with the same noise: the DiT's noise is drawn from a key
per seed, split as the global RNG splits it, and the VAE decoder's NoiseBlocks draw from that
take's key. The numbers are not bit for bit the same: MLX picks its bf16 matmul kernel by the
matrix's shape, so a row computed with others rounds differently. Batched takes stop on the same
step as one-seed takes and are judged the same: on 24 lines × 8 seeds (2026-11-29), whisper
heard the same share and the pitch and length checks gave the same verdict for 191 of 192
takes, the same seed was kept for all 24 lines, and the batch took 170 s against 585 s.
"""
import math
from collections import namedtuple

import mlx.core as mx
import mlx.nn as nn

Take = namedtuple("Take", "audio sample_rate")

# generate's arguments reference cloning doesn't read (VoiceStudio sends them to every mlx-audio model)
IGNORED = {"text", "ref_text", "speed", "lang_code", "voice"}
# generate's defaults, which VoiceStudio leaves as they are
MAX_TOKENS, MIN_TOKENS, INFERENCE_TIMESTEPS, CFG_VALUE = 2000, 2, 10, 2.0


def batches(model, kwargs) -> bool:
    """Whether `model.generate(**kwargs)` is VoxCPM2 cloning a reference clip, the
    mode `takes` batches; any other model or mode is generated one seed at a time."""
    try:
        from mlx_audio.tts.models.voxcpm2.voxcpm2 import Model
    except ImportError:
        return False
    return (isinstance(model, Model) and kwargs.get("ref_audio") is not None
            and not kwargs.get("instruct") and kwargs.get("prompt_audio") is None
            and kwargs.get("prompt_text") is None
            and not set(kwargs) - IGNORED - {"ref_audio", "instruct", "prompt_audio",
                                             "prompt_text"})


def takes(model, seeds, *, text, ref_audio, **_ignored) -> list:
    """Each seed's take of `text` in the voice of `ref_audio`, as a Take (mlx audio, rate)."""
    rows = _prefill(model, text, ref_audio)
    state = _rows(rows, mx.zeros(len(seeds), dtype=mx.int32))
    keys = [mx.random.key(seed) for seed in seeds]
    patches = [[] for _ in seeds]
    active = list(range(len(seeds)))  # the take of each batch row
    decoder = model.feat_decoder
    t_span = mx.linspace(1, 0, INFERENCE_TIMESTEPS + 1)
    t_span = t_span + 1.0 * (mx.cos(math.pi / 2 * t_span) - 1 + t_span)
    for step in range(MAX_TOKENS):
        dit_h = mx.concatenate([model.lm_to_dit_proj(state["lm_hidden"]),
                                model.res_to_dit_proj(state["residual_hidden"])], axis=-1)
        noise = []
        for take in active:
            keys[take], drawn = _normal(keys[take], (1, decoder.in_channels, model.patch_size))
            noise.append(drawn)
        pred_feat = decoder.solve_euler(
            mx.concatenate(noise, axis=0), t_span, dit_h, state["prefix"].transpose(0, 2, 1),
            cfg_value=CFG_VALUE).transpose(0, 2, 1)
        for row, take in enumerate(active):
            patches[take].append(pred_feat[row:row + 1, None, :, :])
        curr_embed = model.enc_to_lm_proj(model.feat_encoder(pred_feat[:, None, :, :]))
        stop = mx.argmax(model.stop_head(nn.silu(model.stop_proj(state["lm_hidden"]))),
                         axis=-1).tolist()
        going = [row for row in range(len(active))
                 if step <= MIN_TOKENS or stop[row] != 1]
        if not going:
            break
        if len(going) < len(active):
            index = mx.array(going, dtype=mx.int32)
            state = _rows(state, index)
            curr_embed, pred_feat = mx.take(curr_embed, index, 0), mx.take(pred_feat, index, 0)
            active = [active[row] for row in going]
        lm_out, state["lm_cache"] = model.base_lm(inputs_embeds=curr_embed,
                                                  cache=state["lm_cache"])
        state["lm_hidden"] = model.fsq_layer(lm_out[:, -1, :])
        res_out, state["res_cache"] = model.residual_lm(
            inputs_embeds=model.fusion_concat_proj(
                mx.concatenate([state["lm_hidden"][:, None, :], curr_embed], axis=-1)),
            cache=state["res_cache"])
        state["residual_hidden"] = res_out[:, -1, :]
        state["prefix"] = pred_feat
    return [Take(_decoded(model, mx.concatenate(patches[take], axis=1).reshape(
        1, -1, model.feat_dim), keys[take]), model.sample_rate) for take in range(len(seeds))]


def _prefill(model, text, ref_audio):
    """generate's reference cloning up to its loop: the clip and the line, for one row."""
    lm_config = model.args.lm_config
    scale_emb = lm_config.scale_emb if lm_config.use_mup else 1.0
    text_token = mx.array(model._tokenize(text) + [model.audio_start_token], dtype=mx.int32)
    text_length = text_token.shape[0]
    ref_tokens, ref_feats, ref_t_mask, ref_a_mask = model._make_ref_prefix(
        model._encode_wav(ref_audio, padding_mode="right"))
    text_pad_feat = mx.zeros((text_length, model.patch_size, model.audio_vae.latent_dim))
    text_token = mx.concatenate([ref_tokens, text_token])[None, :]
    audio_feat = mx.concatenate([ref_feats, text_pad_feat], axis=0)[None]
    text_mask = mx.concatenate([ref_t_mask, mx.ones(text_length, dtype=mx.float32)])[None]
    audio_mask = mx.concatenate([ref_a_mask, mx.zeros(text_length, dtype=mx.float32)])[None]

    feat_embed = model.enc_to_lm_proj(model.feat_encoder(audio_feat))
    text_embed = model.base_lm.embed_tokens(text_token) * scale_emb
    combined = text_mask[:, :, None] * text_embed + audio_mask[:, :, None] * feat_embed
    enc_outputs, lm_cache = model.base_lm(combined)
    enc_outputs = (model.fsq_layer(enc_outputs) * audio_mask[:, :, None]
                   + enc_outputs * text_mask[:, :, None])
    residual_outputs, res_cache = model.residual_lm(model.fusion_concat_proj(
        mx.concatenate([enc_outputs, audio_mask[:, :, None] * feat_embed], axis=-1)))
    return dict(lm_cache=lm_cache, res_cache=res_cache, lm_hidden=enc_outputs[:, -1, :],
                residual_hidden=residual_outputs[:, -1, :], prefix=audio_feat[:, -1, :, :])


def _rows(state, index):
    """The batch state kept for the rows at `index` (an mx.array of row numbers)."""
    def kept(x):
        return mx.take(x, index, axis=0)
    return dict(lm_cache=[tuple(kept(t) for t in layer) for layer in state["lm_cache"]],
                res_cache=[tuple(kept(t) for t in layer) for layer in state["res_cache"]],
                lm_hidden=kept(state["lm_hidden"]),
                residual_hidden=kept(state["residual_hidden"]), prefix=kept(state["prefix"]))


def _normal(key, shape):
    """The next normal draw of a take whose RNG is `key`, as the global RNG would draw it."""
    key, sub = mx.random.split(key)
    return key, mx.random.normal(shape, key=sub)


class _Drawn:
    """mx.random.normal for code drawing from the global RNG (the VAE decoder's NoiseBlocks),
    drawing from `key` instead, as the global RNG would were its state `key`."""

    def __init__(self, key, normal):
        self.key, self.normal = key, normal

    def __call__(self, shape, dtype=mx.float32, **kwargs):
        self.key, sub = mx.random.split(self.key)
        return self.normal(shape, dtype, key=sub, **kwargs)


def _decoded(model, feats, key):
    """The take's audio, decoded with the RNG its one-seed run has when it decodes. Not
    thread-safe: mx.random.normal is swapped while it runs (VoiceStudio generates one at a
    time, on its GPU pool)."""
    normal = mx.random.normal
    mx.random.normal = _Drawn(key, normal)
    try:
        return model.audio_vae.decode(feats).flatten()
    finally:
        mx.random.normal = normal
