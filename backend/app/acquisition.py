
"""Optional live RTL-SDR scan service. Hardware is never assumed to be present."""
from __future__ import annotations
import asyncio
from datetime import datetime, timezone
import numpy as np
from .signal_processing import power_spectrum, estimate_noise_floor, detect_active_bins
from .sdr_source import open_receiver

class AcquisitionManager:
    def __init__(self):
        self.sdr=None; self.task=None; self.running=False; self.mode="offline"
        self.current_band=None; self.last_error=None; self.receiver_count=0
        self.fft_size=1024; self.window="hann"; self.refresh_seconds=0.5
    def status(self):
        return {"running":self.running,"mode":self.mode,"current_band":self.current_band,
                "receiver_connected":self.sdr is not None,"last_error":self.last_error,
                "fft_size":self.fft_size,"window":self.window}
    async def stop(self):
        self.running=False
        if self.task and self.task is not asyncio.current_task():
            self.task.cancel()
            try: await self.task
            except asyncio.CancelledError: pass
        self.task=None
        if self.sdr:
            try:self.sdr.close()
            except Exception:pass
        self.sdr=None; self.mode="offline"
    async def start_scan(self,bands,broadcast,store_detection,focused_id=None):
        if self.running: return
        self.running=True; self.mode="rtl_sdr"; self.last_error=None
        self.task=asyncio.create_task(self._loop(bands,broadcast,store_detection,focused_id))
    async def _loop(self,bands,broadcast,store_detection,focused_id):
        try:
            self.sdr=None
            for attempt in range(5):
                try:
                    self.sdr=open_receiver()
                    break
                except Exception as exc:
                    self.last_error=f"Receiver connection attempt {attempt+1}/5 failed: {exc}"
                    await broadcast({"type":"acquisition_error","message":self.last_error})
                    if attempt==4: raise
                    await asyncio.sleep(2)
            self.receiver_count=1
            while self.running:
                chosen=[b for b in bands if b["enabled"]]
                if focused_id is not None:
                    chosen=[b for b in chosen if b["id"]==focused_id]
                if not chosen: raise RuntimeError("No enabled target bands are configured.")
                for band in chosen:
                    if not self.running: break
                    self.current_band=band["name"]
                    sample_rate=float(band["sample_rate"] or 2.4e6)
                    self.sdr.sample_rate=sample_rate
                    self.sdr.center_freq=float(band["center_mhz"])*1e6
                    try:
                        raw=await asyncio.to_thread(self.sdr.read_samples,262144)
                    except Exception as read_error:
                        try:self.sdr.close()
                        except Exception:pass
                        self.sdr=None
                        for attempt in range(5):
                            await broadcast({"type":"acquisition_error","message":f"Receiver disconnected; reconnect attempt {attempt+1}/5."})
                            try:
                                self.sdr=open_receiver()
                                self.sdr.sample_rate=sample_rate
                                self.sdr.center_freq=float(band["center_mhz"])*1e6
                                raw=await asyncio.to_thread(self.sdr.read_samples,262144)
                                break
                            except Exception:
                                try:
                                    if self.sdr:self.sdr.close()
                                except Exception:pass
                                self.sdr=None
                                if attempt==4: raise RuntimeError(f"RTL-SDR reconnect failed after 5 attempts: {read_error}")
                                await asyncio.sleep(2)
                    iq=np.asarray(raw,dtype=np.complex64)
                    n=min(self.fft_size, len(iq))
                    offsets,power=power_spectrum(iq[:n],n,self.window)
                    noise=estimate_noise_floor(power)
                    mask=detect_active_bins(power,noise,6.0)
                    peak=int(np.argmax(power))
                    peak_offset=float(offsets[peak]*sample_rate)
                    peak_mhz=float(band["center_mhz"])+(peak_offset/1e6)
                    frame={"type":"spectrum_frame","timestamp":datetime.now(timezone.utc).isoformat(),
                      "band":band["name"],"center_frequency_mhz":float(band["center_mhz"]),
                      "sample_rate_hz":sample_rate,"fft_size":n,"frequency_offset_hz":offsets.astype(float).tolist(),
                      "power_db":power.astype(float).tolist(),"noise_floor_db":noise,
                      "active_bin_count":int(mask.sum()),"peak_frequency_mhz":peak_mhz,
                      "peak_power_db":float(power[peak]),"snr_db":float(power[peak]-noise),"source":"rtl_sdr"}
                    await broadcast(frame)
                    if mask.any():
                        await store_detection(band,peak_mhz,float(power[peak]),noise,int(mask.sum()),frame["timestamp"])
                    await asyncio.sleep(float(band["dwell_seconds"]))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error=f"{type(exc).__name__}: {exc}"
            self.mode="error"
            await broadcast({"type":"acquisition_error","message":self.last_error})
        finally:
            self.running=False
            if self.sdr:
                try:self.sdr.close()
                except Exception:pass
            self.sdr=None
            if self.mode!="error": self.mode="offline"
            await broadcast({"type":"acquisition_status","status":self.status()})
