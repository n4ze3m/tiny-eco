"""Augmentation applied to log-mel batches on the GPU, to imitate real microphones and rooms.

Everything works on stored features, so no raw audio is needed during training:
  tempo   - stretch or squeeze time by up to 10%
  reverb  - add a decaying tail of earlier frames (an approximation of room echo)
  noise   - mix in recorded noise, other speech from the batch, or a steady hiss, at a random level
  eq/gain - a smooth random tilt across frequency plus an overall level change
Noise and reverb are added in the power domain, where sounds roughly add up.
"""
import random

import torch
import torch.nn.functional as F


def tempo(x, n, low=0.9, high=1.1, rate=None, mode="linear"):
    rate = random.uniform(low, high) if rate is None else rate
    t = max(1, int(round(x.shape[1] / rate)))
    if mode == "linear":
        y = F.interpolate(x.transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
    else:
        y = F.interpolate(x[:, None], size=(t, x.shape[2]), mode="bicubic", align_corners=False)[:, 0]
    return y, torch.clamp((n.float() / rate).round().long(), min=1, max=t)


def reverb(power, prob=0.3, taps=60, frame_s=0.01):
    b, t, m = power.shape
    dev = power.device
    pick = (torch.rand(b, device=dev) < prob).float()
    t60 = 0.2 + 0.7 * torch.rand(b, device=dev)
    k = torch.arange(1, taps + 1, device=dev).float()
    decay = torch.exp(-13.8 * k[None, :] * frame_s / t60[:, None])
    level = 10 ** ((-12 + 9 * torch.rand(b, device=dev)) / 10)
    kernel = decay / decay.sum(1, keepdim=True) * level[:, None] * pick[:, None]
    weight = kernel.flip(1).repeat_interleave(m, dim=0).unsqueeze(1)
    flat = F.pad(power.permute(0, 2, 1).reshape(1, b * m, t), (taps, 0))
    tail = F.conv1d(flat, weight, groups=b * m)[..., :t]
    return power + tail.reshape(b, m, t).permute(0, 2, 1)


def _mix(power, n, other, prob, snr_low, snr_high):
    b, t, m = power.shape
    dev = power.device
    valid = (torch.arange(t, device=dev)[None, :] < n[:, None]).float()[:, :, None]
    signal = (power * valid).sum((1, 2)) / (n.float() * m)
    level = other.mean((1, 2)).clamp_min(1e-12)
    snr = snr_low + (snr_high - snr_low) * torch.rand(b, device=dev)
    scale = signal / level / 10 ** (snr / 10) * (torch.rand(b, device=dev) < prob).float()
    return power + scale[:, None, None] * other


def add_noise(power, n, bank=None, noise_prob=0.4, babble_prob=0.15, hiss_prob=0.2):
    b, t, m = power.shape
    dev = power.device
    if bank is not None:
        length = bank.shape[0]
        start = torch.randint(0, max(1, length - t), (b,), device=dev)
        idx = (start[:, None] + torch.arange(t, device=dev)[None, :]) % length
        power = _mix(power, n, bank[idx], noise_prob, 3, 25)
    if b > 1:
        power = _mix(power, n, power.roll(1, 0).detach(), babble_prob, 10, 25)
    slope = -0.08 + 0.10 * torch.rand(b, 1, 1, device=dev)
    hiss = torch.exp(slope * torch.arange(m, device=dev)[None, None, :]) * (1 + 0.1 * torch.randn(b, t, 1, device=dev)).abs()
    return _mix(power, n, hiss, hiss_prob, 5, 30)


def _mel_centres(m=80, fmax=8000.0):
    top = 2595.0 * torch.log10(torch.tensor(1.0 + fmax / 700.0))
    mel = torch.linspace(0, float(top), m + 2)[1:-1]
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def band_limit(power, prob=0.15):
    """Imitates telephone and low-bandwidth audio: energy above a cut-off (and sometimes below a low
    cut-off) is turned down by 15 to 60 dB. Exact in the power domain up to mel resolution."""
    b, t, m = power.shape
    dev = power.device
    freq = _mel_centres(m).to(dev)[None, :]
    pick = torch.rand(b, 1, device=dev) < prob
    phone = torch.rand(b, 1, device=dev) < 0.6
    cut = torch.where(phone, 3200 + 800 * torch.rand(b, 1, device=dev), 2500 + 5000 * torch.rand(b, 1, device=dev))
    width = 200 + 600 * torch.rand(b, 1, device=dev)
    depth_db = 15 + 45 * torch.rand(b, 1, device=dev)
    att_db = depth_db * ((freq - cut) / width).clamp(0, 1)
    low_pick = torch.rand(b, 1, device=dev) < 0.5
    low_cut = 80 + 270 * torch.rand(b, 1, device=dev)
    low_db = (6 + 24 * torch.rand(b, 1, device=dev)) * ((low_cut - freq) / low_cut).clamp(0, 1)
    att_db = att_db + torch.where(low_pick, low_db, torch.zeros_like(low_db))
    gain = torch.where(pick, 10 ** (-att_db / 10), torch.ones_like(att_db))
    return power * gain[:, None, :]


def eq_gain(x, prob=0.7, gain_low=-1.5, gain_high=1.5):
    b, t, m = x.shape
    dev = x.device
    bins = torch.arange(m, device=dev).float()[None, :]
    curve = torch.zeros(b, m, device=dev)
    for j in (1, 2, 3):
        phase = torch.rand(b, 1, device=dev) * m
        curve = curve + 0.5 * torch.randn(b, 1, device=dev) * torch.cos(torch.pi * j * (bins + phase) / m)
    gain = gain_low + (gain_high - gain_low) * torch.rand(b, 1, device=dev)
    pick = (torch.rand(b, 1, device=dev) < prob).float()
    return x + ((curve + gain) * pick)[:, None, :]


def edges(x, n, strength=1.0, trim_prob=0.35, pad_prob=0.25, max_pad=64, step=8, margin=10, drop=8.0):
    """Random clip edges, so the model does not depend on how a recording was cut.

    On each side of every clip, independently: with trim_prob the quiet lead-in (or tail) is cut away, so speech
    starts at the very first frame; with pad_prob up to max_pad frames of silence are added instead. Frames count
    as quiet when their level is more than `drop` (natural-log units, 8.0 is 35 dB) below the clip's loudest
    frame; `margin` quiet frames are always kept. The rule must be this careful: with 20 dB and 3 frames the cut
    took more than 50 ms off the last word in 13 to 65% of clips, and a model trained that way learned to drop
    words at clip edges. Added silence is either true digital silence or the clip's own
    background level. Changes at the front are whole multiples of `step` frames, so per-frame targets at a
    coarser rate can be moved along.

    x: (B, T, 80) log-mel, n: (B,) lengths. Returns the new x and n, and how many frames each clip moved to the
    right (negative when its front was cut).
    """
    b, t, m = x.shape
    dev = x.device
    at = torch.arange(t, device=dev)[None, :]
    valid = at < n[:, None]
    level = x.mean(-1).masked_fill(~valid, float("-inf"))
    loud = level > (level.amax(1, keepdim=True) - drop)
    first = torch.where(loud, at, t).amin(1)
    last = torch.where(loud, at, -1).amax(1)
    lead = (first - margin).clamp_min(0)  # quiet frames that may be cut at the front
    tail = (n - 1 - last - margin).clamp_min(0)

    def choose(quiet, whole):
        u = torch.rand(b, device=dev)
        cut = (quiet * (0.5 + 0.5 * torch.rand(b, device=dev))).long()
        pad = torch.randint(1, max_pad // step + 1, (b,), device=dev) * step
        if whole:
            cut = cut // step * step
        trim = u < trim_prob * strength
        add = (u >= trim_prob * strength) & (u < (trim_prob + pad_prob) * strength)
        return cut * trim, pad * add

    cut_f, pad_f = choose(lead, True)
    cut_b, pad_b = choose(tail, False)
    kept = n - cut_f - cut_b
    new_n = pad_f + kept + pad_b
    out_at = torch.arange(int(new_n.max()), device=dev)[None, :]
    inside = (out_at >= pad_f[:, None]) & (out_at < (pad_f + kept)[:, None])
    src = (out_at - pad_f[:, None] + cut_f[:, None]).clamp(0, t - 1)
    out = x.gather(1, src[:, :, None].expand(-1, -1, m))
    # What silence looks like: the clip's own quietest level in each band, or nothing at all (a muted input).
    ordered = x.masked_fill(~valid[:, :, None], float("inf")).sort(1).values
    floor = ordered.gather(1, (n * 0.05).long().clamp(max=t - 1)[:, None, None].expand(-1, 1, m))
    quiet = floor + 0.5 * torch.randn(b, out.shape[1], m, device=dev)
    muted = torch.rand(b, 1, 1, device=dev) < 0.3
    quiet = torch.where(muted, torch.full_like(quiet, -23.03), quiet)
    out = torch.where(inside[:, :, None], out, quiet)
    return out, new_n, pad_f - cut_f


def augment(x, n, bank=None, strength=1.0, tempo_prob=0.6, tempo_mode="linear", band_prob=0.0,
            gain_low=-1.5, gain_high=1.5, return_rate=False):
    """x: (B, T, 80) raw log-mel, n: (B,) lengths. Returns augmented log-mel and new lengths.

    strength scales how often echo and noise are added (1.0 = the original setting).
    band_prob is how often a clip is made telephone-like. gain_low/high set the loudness range in
    natural-log units (1 unit is about 4.3 dB). With return_rate the tempo factor is returned too, so
    that per-frame targets can be stretched the same way.
    """
    x = x.float()
    rate = 1.0
    if random.random() < tempo_prob:
        rate = random.uniform(0.9, 1.1)
        x, n = tempo(x, n, rate=rate, mode=tempo_mode)
    power = torch.exp(x)
    power = reverb(power, prob=0.3 * strength)
    power = add_noise(power, n, bank, noise_prob=0.4 * strength, babble_prob=0.15 * strength, hiss_prob=0.2 * strength)
    if band_prob > 0:
        power = band_limit(power, band_prob)
    out = eq_gain(torch.log(power.clamp_min(1e-10)), gain_low=gain_low, gain_high=gain_high)
    return (out, n, rate) if return_rate else (out, n)
