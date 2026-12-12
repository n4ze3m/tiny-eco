import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 80


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SAMPLE_RATE, fmin=0.0, fmax=8000.0):
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    points = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    bank = np.zeros((n_fft // 2 + 1, n_mels), np.float32)
    for i in range(n_mels):
        left, centre, right = points[i : i + 3]
        bank[:, i] = np.maximum(0, np.minimum((freqs - left) / (centre - left), (right - freqs) / (right - centre)))
    return bank


_BANK = mel_filterbank()
_WINDOW = np.hanning(WIN + 1)[:-1].astype(np.float32)


def log_mel(wave):
    """16 kHz float waveform in [-1, 1] -> (frames, 80) log-mel, one frame per 10 ms."""
    wave = np.pad(wave.astype(np.float32), WIN // 2, mode="reflect")
    n = 1 + (len(wave) - WIN) // HOP
    frames = np.lib.stride_tricks.as_strided(
        wave, shape=(n, WIN), strides=(wave.strides[0] * HOP, wave.strides[0]), writeable=False
    )
    power = np.abs(np.fft.rfft(frames * _WINDOW, N_FFT)) ** 2
    return np.log(np.maximum(power.astype(np.float32) @ _BANK, 1e-10))


# Compact storage for large training sets: one byte per value, steps of 1/7 in the natural-log domain
# (about 0.6 dB), covering everything from the floor of log_mel up to very loud audio.
MEL_U8_OFFSET, MEL_U8_SCALE = 23.1, 7.0


def mel_to_u8(mel):
    return np.clip(np.rint((mel.astype(np.float32) + MEL_U8_OFFSET) * MEL_U8_SCALE), 0, 255).astype(np.uint8)


def mel_from_u8(stored):
    return (stored.astype(np.float32) / MEL_U8_SCALE - MEL_U8_OFFSET).astype(np.float16)
