"""Local pacing pauses only our CUDA workload. No driver settings are changed."""
import subprocess,time,os
def temperature():
    try:
        out=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],
            timeout=3,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return int(out.splitlines()[0])
    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):
        return None
class Cadence:
    def __init__(self):
        self.start=time.monotonic();self.temp=None;self.last=-10.;self.count=0;self.paused=0.
        self.can_fallback=False
    def __call__(self,dev):
        if str(dev).startswith('cuda'):
            import torch
            torch.cuda.synchronize()
            now=time.monotonic()
            dt=min(2.,now-self.start)
            if now-self.last>2.:
                self.temp=temperature();self.last=now
            self.count+=1
            if self.temp is not None and self.temp>=82:
                while self.temp is not None and self.temp>80:
                    time.sleep(1.)
                    self.temp=temperature()
                    if self.can_fallback and time.monotonic()-now>16.:
                        raise CoolingPause()
            else:
                ratio=.6 if self.temp is None else (2. if self.temp>=80 else (1.2 if self.temp>=78 else (.68 if self.temp>=76 else .22)))
                time.sleep(max(.01,ratio*dt))
            self.paused+=time.monotonic()-now
            self.start=time.monotonic()
class CoolingPause(Exception):
    """Model can be trained from scratch on the CPU without changing the batch law."""
cadence=Cadence()
