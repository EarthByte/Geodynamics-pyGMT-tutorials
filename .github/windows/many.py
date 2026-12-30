"""Start several copies of stress.py side by side, some of them in a Jupyter kernel, and say how each ended."""
import glob
import os
import subprocess
import sys

minutes, copies = sys.argv[1], int(sys.argv[2])
here = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KERNEL = f'''
import sys, nbformat, nbclient
nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
    "import sys; sys.path.insert(0, r'{here}'); import stress; stress.loop({minutes}, show=True)")])
try:
    nbclient.NotebookClient(nb, timeout=3600, kernel_name="python3").execute()
    print("KERNEL SOUND")
except Exception as e:
    print("KERNEL", type(e).__name__, str(e)[-300:])
'''
env = dict(os.environ, PYTHONFAULTHANDLER="1", PYTHONIOENCODING="utf-8")
running = []
for i in range(copies):
    command = [sys.executable, "-c", KERNEL] if i % 2 else [sys.executable, os.path.join(here, "stress.py"), minutes]
    log = open(f"copy_{i}.log", "w", encoding="utf-8")
    running.append((i, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)))
for i, p in running:
    code = p.wait()
    print(f"=== copy {i} ({'kernel' if i % 2 else 'plain'}): exit code {code & 0xffffffff:#x}")
    text = open(f"copy_{i}.log", encoding="utf-8", errors="replace").read()
    print(text[-3500:])
for f in sorted(glob.glob("stress_*.txt")):
    lines = open(f).read().splitlines()
    print(f, "|", " | ".join(lines[-2:]))
