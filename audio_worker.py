import threading
import time
import queue
from dataclasses import dataclass
import numpy as np
import sounddevice as sd
from dsp_utils import rms_dbfs, peak_dbfs

@dataclass
class AudioConfig:
    device: int
    sample_rate: int
    block_sec: float

class AudioWorker:
    """
    Produces messages into out_q:
      ("sample", (tsec, rms_dbfs, peak_dbfs, max_abs, overflow_int))
      ("error", "message")
      ("stopped", None)
    """
    def __init__(self, out_q: queue.Queue):
        self.out_q = out_q
        self.stop_event = threading.Event()
        self.thread = None
        self.running = False

    def start(self, cfg: AudioConfig):
        if self.running:
            return
        self.stop_event.clear()
        self.running = True
        self.thread = threading.Thread(target=self._loop, args=(cfg,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _loop(self, cfg: AudioConfig):
        try:
            sr = int(cfg.sample_rate)
            block_sec = float(cfg.block_sec)
            blocksize = max(1, int(sr * block_sec))
            start = time.time()

            with sd.InputStream(
                samplerate=sr,
                channels=1,
                device=cfg.device,
                dtype="float32",
                blocksize=blocksize,
            ) as stream:
                while not self.stop_event.is_set():
                    data, overflowed = stream.read(blocksize)
                    x = data[:, 0].astype(np.float32)

                    r = rms_dbfs(x)
                    p = peak_dbfs(x)
                    mx = float(np.max(np.abs(x)))
                    tsec = time.time() - start

                    self.out_q.put(("sample", (tsec, r, p, mx, int(overflowed))))

            self.out_q.put(("stopped", None))
        except Exception as e:
            self.out_q.put(("error", str(e)))
        finally:
            self.running = False
