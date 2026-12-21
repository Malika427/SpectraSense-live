"""Optional RTL-SDR acquisition adapter. Not enabled unless hardware and pyrtlsdr are installed."""
TARGET_BANDS={
 "FM broadcast":(98.0e6,240e3),"Aviation voice":(127.0e6,250e3),
 "NOAA weather":(162.4e6,250e3),"VHF data / pager":(150.0e6,250e3),
 "433 MHz ISM":(433.92e6,250e3),"ADS-B":(1090.0e6,2.4e6)
}
def open_receiver(sample_rate=2.4e6):
    try:
        from rtlsdr import RtlSdr
    except ImportError as exc:
        raise RuntimeError("pyrtlsdr is not installed. Install the RTL-SDR driver and pyrtlsdr before live capture.") from exc
    sdr=RtlSdr()
    sdr.sample_rate=sample_rate
    return sdr
def capture_block(sdr,center_frequency_hz,sample_count=262144):
    sdr.center_freq=center_frequency_hz
    return sdr.read_samples(sample_count)
