import numpy as np
def power_spectrum(iq_samples, fft_size=1024, window="hann"):
    """Return frequency-bin offsets and power (dB) for complex I/Q samples.
    This function requires real I/Q samples; it must not be fed metadata CSV columns.
    """
    x=np.asarray(iq_samples,dtype=np.complex64)
    if x.ndim!=1 or len(x)<fft_size: raise ValueError("Provide a 1-D complex I/Q block at least fft_size samples long")
    x=x[:fft_size]
    if window=="hann": win=np.hanning(fft_size)
    elif window=="hamming": win=np.hamming(fft_size)
    elif window=="rectangular": win=np.ones(fft_size)
    else: raise ValueError("Unsupported window")
    spec=np.fft.fftshift(np.fft.fft(x*win))
    power=(np.abs(spec)**2)/(np.sum(win**2)+1e-12)
    return np.fft.fftshift(np.fft.fftfreq(fft_size)),10*np.log10(power+1e-12)
def estimate_noise_floor(power_db, percentile=20):
    return float(np.percentile(np.asarray(power_db),percentile))
def detect_active_bins(power_db,noise_floor_db,margin_db=6):
    p=np.asarray(power_db)
    return p > (noise_floor_db+margin_db)
