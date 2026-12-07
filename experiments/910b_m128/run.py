"""Start and stop only this invocation's service process group."""
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parent
run=root/sys.argv[1]
run.mkdir()
env=dict(os.environ,RUN_DIR=str(run))
context=env.get('DSV32_DEMO_CONTEXT','65536')
base='http://127.0.0.1:8068'
with (run/'server.log').open('w') as out:
    server=subprocess.Popen(['bash',str(root/'launch.sh')],env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
try:
    for _ in range(900):
        if server.poll() is not None:
            raise RuntimeError('server startup failed')
        try:
            with urllib.request.urlopen(base+'/health',timeout=2) as r:
                if r.status==200:break
        except OSError:
            pass
        time.sleep(1)
    else:
        raise TimeoutError('server readiness')
    subprocess.run([sys.executable,str(root/'e2e_client.py'),'--base-url',base,'--batch',env.get('DSV32_MAX_NUM_SEQS','6'),
                    '--input-tokens',context,'--output-tokens',env.get('OUTPUT','128'),
                    '--mode','paired','--output-dir',str(run/'request')],check=True)
    time.sleep(3)
finally:
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try: server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL)
            server.wait()
