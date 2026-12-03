"""Small process-group guard for bounded sequential probes; no training framework changes."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('receipt',type=Path);p.add_argument('seconds',type=int);p.add_argument('command',nargs=argparse.REMAINDER)
a=p.parse_args()
start=time.monotonic(); maxrss=0; minavail=psutil.virtual_memory().available; swap0=psutil.swap_memory().used; reason=None
if minavail<4*1024**3:
    reason='initial_available_below_4_GiB'; rc=77
else:
    proc=subprocess.Popen(a.command,start_new_session=True)
    try:
        root=psutil.Process(proc.pid)
        low=0
        while proc.poll() is None:
            rss=0
            try: children=[root,*root.children(recursive=True)]
            except psutil.NoSuchProcess: children=[]
            for q in children:
                try: rss+=q.memory_info().rss
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            available=psutil.virtual_memory().available
            maxrss=max(maxrss,rss); minavail=min(minavail,available)
            low=low+1 if (available<1.5*1024**3 or rss>8.5*1024**3 or psutil.swap_memory().used-swap0>96*1024**2) else 0
            if time.monotonic()-start>a.seconds: reason='deadline'
            if low>=3: reason='memory_guard'
            if reason: break
            time.sleep(.25)
    finally:
        if proc.poll() is None:
            try: os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL); proc.wait()
    rc=proc.returncode
row=dict(exit_code=rc,guard_reason=reason,elapsed_s=time.monotonic()-start,peak_tree_rss_mib=maxrss/1024**2,min_available_mib=minavail/1024**2,swap_growth_mib=(psutil.swap_memory().used-swap0)/1024**2)
a.receipt.write_text(json.dumps(row,indent=2)+'\n')
raise SystemExit(1 if reason or rc else 0)
