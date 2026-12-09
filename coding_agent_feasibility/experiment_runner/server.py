"""Own only the server process launched by this experiment."""
import json, subprocess, time, signal, os, socket
from urllib.request import urlopen
from pathlib import Path

def command(root, spec, cache, save_dir, idle_saving=None):
    idle_saving = bool(cache) if idle_saving is None else idle_saving
    return [str(root/'llama.cpp/build/bin/llama-server'), '-hf','Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M','-ngl','99','-c',str(spec['pool']),'-np',str(spec['slots']),'--kv-unified','--kv-unified-per-slot',str(spec['per_slot']),'--cache-type-k','f16','--cache-type-v','f16','--cache-ram',str(cache),'--cache-idle-slots' if idle_saving else '--no-cache-idle-slots','--cache-prompt','--no-context-shift','--slot-save-path',str(save_dir)+'/', '--metrics','--slots','--verbose','--host','127.0.0.1','--port',str(spec['port'])]

class Server:
    def __init__(self, cmd, log, port, root):
        self.cmd,self.log,self.port,self.root=cmd,log,port,root
        self.proc=None; self.file=None
    def __enter__(self):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            sock.bind(('127.0.0.1',self.port)) # refuse existing server
        self.file=self.log.open('wb')
        try:
            self.anchor={'wall_s':time.time(),'mono_s':time.perf_counter()}
            self.proc=subprocess.Popen(self.cmd,cwd=self.root,stdout=self.file,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                if self.proc.poll() is not None: raise RuntimeError(f'Server exited {self.proc.returncode}')
                try:
                    with urlopen(f'http://127.0.0.1:{self.port}/health',timeout=2) as r:
                        if json.load(r).get('status')=='ok': return self
                except (OSError,ValueError): pass
                time.sleep(.5)
            raise TimeoutError('Server health timeout')
        except BaseException:
            self.close(); raise
    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(self.proc.pid,signal.SIGTERM)
            try: self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid,signal.SIGKILL); self.proc.wait()
        if self.file: self.file.close()
    def __exit__(self,*args): self.close()
