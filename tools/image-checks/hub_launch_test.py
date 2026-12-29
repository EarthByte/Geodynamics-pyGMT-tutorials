#!/usr/bin/env python3
"""
Launch this image's notebook server the way a BinderHub does, and log in to it.

A BinderHub that requires a login starts the image with `jupyterhub-singleuser`
and the user reaches JupyterLab through the Hub's OAuth handshake. This script
reproduces that inside the image, with no Kubernetes and no BinderHub:

  1. a JupyterHub of the requested version goes into a throw-away virtual
     environment, together with a proxy;
  2. the Hub spawns the image's own `jupyterhub-singleuser` (the one on PATH,
     not the virtual environment's);
  3. a scripted browser logs in, waits for the server, opens JupyterLab through
     the OAuth redirects and fetches the scripts its page loads, starts a kernel
     and runs a cell in it over the websocket, and asks for the nbgitpuller
     page;
  4. many more kernels are started one after another, and each is sent a cell
     the moment its websocket opens.

Step 4 is there because a kernel can fail to start in a way that a single try
seldom shows. A cell that arrives while a new kernel is still answering the
server's first questions is the hardest case for it, and a kernel that loses
that cell looks idle and never runs it. The default of 150 kernels, with the
two Hub versions the publish workflow asks for, makes 300 starts for each image:
a fault that strikes one start in a hundred is caught 19 times in 20.

Run it in the image, as the image's own user, once per Hub version of interest
(check_image.sh does this for the versions it is given):

    docker run --rm -v $PWD/tools/image-checks:/image-checks:ro \\
        ghcr.io/earthbyte/geodyn-pygmt:<tag> \\
        python3 /image-checks/hub_launch_test.py --hub 5.6.0

Exit status 0 means every step passed. The Hub version need not equal the
version of jupyterhub in the image, and trying more than one is the point: the
Hub behind a BinderHub is not ours to choose. A single-user server from
jupyterhub 6 works behind Hubs back to 2.x; a Hub older than 2.0 never sees the
server come up, and the launch times out.

An old Hub may need old dependencies in its own environment, for example
`--hub 3.1.1 --hub-requires 'sqlalchemy<2'`.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import requests

USER = "student"
# The proxy the Hub starts. This one is pure Python, so the test needs no Node.
PROXY = "configurable-http-proxy==0.4.0"


def log(msg):
    print(msg, flush=True)


def make_hub_env(venv, hub_version, extra=()):
    """A virtual environment holding the Hub and a proxy, and nothing else."""
    made = subprocess.run([sys.executable, "-m", "venv", venv],
                          capture_output=True, text=True)
    pip = [f"{venv}/bin/python", "-m", "pip"]
    if made.returncode != 0:
        # Debian and Ubuntu ship python3 without ensurepip unless python3-venv
        # is installed; build the environment bare and drive it with our pip.
        shutil.rmtree(venv, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv],
                       check=True)
        pip = [sys.executable, "-m", "pip", "--python", f"{venv}/bin/python"]
    subprocess.run(pip + ["install", "--quiet", "--disable-pip-version-check",
                          f"jupyterhub=={hub_version}",
                          PROXY, *extra], check=True)
    out = subprocess.run([f"{venv}/bin/python", "-c",
                          "import jupyterhub; print(jupyterhub.__version__)"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


CONFIG = """
c = get_config()  # noqa: F821
c.JupyterHub.authenticator_class = "dummy"
c.Authenticator.allow_all = True
c.JupyterHub.spawner_class = "simple"
c.SimpleLocalProcessSpawner.home_dir_template = "{work}/home/{{username}}"
c.Spawner.cmd = ["{singleuser}"]
c.Spawner.default_url = "/lab"
c.Spawner.start_timeout = 180
c.Spawner.http_timeout = 180
c.JupyterHub.bind_url = "http://127.0.0.1:{public}"
c.JupyterHub.hub_bind_url = "http://127.0.0.1:{hub}"
c.ConfigurableHTTPProxy.command = ["{venv}/bin/configurable-http-proxy"]
c.ConfigurableHTTPProxy.api_url = "http://127.0.0.1:{api}"
c.JupyterHub.db_url = "sqlite:///{work}/hub.sqlite"
c.JupyterHub.cookie_secret_file = "{work}/cookie_secret"
c.JupyterHub.pid_file = "{work}/hub.pid"
"""


class Failed(Exception):
    pass


def step(name, ok, detail=""):
    log(f"  [{'ok' if ok else 'FAILED'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        raise Failed(name)


def run_cell(base, session, kernel_id, code, timeout=120):
    """Execute `code` in a kernel over the websocket, as a notebook does.

    The cell is sent once, the moment the websocket is open, and the kernel has
    `timeout` seconds to reply. Returns the reply's status and what the cell
    printed. With no reply the status says what the kernel did do, which tells
    a cell that is slow from a request that was never read.
    """
    import websocket  # websocket-client, a dependency of jupyter_server

    cookies = "; ".join(f"{c.name}={c.value}" for c in session.cookies)
    url = (base.replace("http://", "ws://")
           + f"/user/{USER}/api/kernels/{kernel_id}/channels")
    ws = websocket.create_connection(url, header=[f"Cookie: {cookies}"],
                                     origin=base, timeout=timeout)

    def send(msg_type, content, channel="shell"):
        msg_id = uuid.uuid4().hex
        ws.send(json.dumps({
            "header": {"msg_id": msg_id, "msg_type": msg_type, "username": USER,
                       "session": uuid.uuid4().hex, "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": channel,
            "content": content}))
        return msg_id

    def answers(msg_id, seconds):
        """What comes back for msg_id: everything up to its reply and the
        `idle` that follows the last output, whichever order they come in."""
        got, replied, idle = [], False, False
        deadline = time.time() + seconds
        while time.time() < deadline and not (replied and idle):
            ws.settimeout(max(0.1, deadline - time.time()))
            try:
                msg = json.loads(ws.recv())
            except websocket.WebSocketTimeoutException:
                break
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            got.append(msg)
            kind = msg["header"]["msg_type"]
            if kind.endswith("_reply"):
                # the reply is what counts; give trailing output ten seconds
                replied, deadline = True, min(deadline, time.time() + 10)
            elif kind == "status" and msg["content"]["execution_state"] == "idle":
                idle = True
        return got

    try:
        got = answers(send("execute_request", {
            "code": code, "silent": False, "store_history": False,
            "user_expressions": {}, "allow_stdin": False}), timeout)
        kinds = [msg["header"]["msg_type"] for msg in got]
        printed = "".join(
            msg["content"]["text"] if kind == "stream"
            else "\n".join(msg["content"]["traceback"]) if kind == "error" else ""
            for kind, msg in zip(kinds, got)).strip()
        if "execute_reply" in kinds:
            return got[kinds.index("execute_reply")]["content"]["status"], printed
        if "execute_input" in kinds:
            did = "the kernel started the cell and did not finish it"
        elif answers(send("kernel_info_request", {}, "control"), 10):
            did = ("the kernel answers on its control channel and never read "
                   "the request on its shell channel")
        else:
            did = "the kernel answers on neither its shell nor its control channel"
        return f"no reply in {timeout} s: {did}", printed
    finally:
        ws.close()


def outcome(status, printed):
    """One line for the log: the cell's last line, or what went wrong."""
    last = re.sub(r"\x1b\[[0-9;]*m", "", printed).splitlines()[-1] if printed else ""
    if status == "ok":
        return last or "status ok, nothing printed"
    said = status if status.startswith("no reply") else f"status {status}"
    return said + (f" -- {last}" if last else "")


def browse(base, cell, wait, kernels):
    s = requests.Session()

    r = s.get(f"{base}/hub/login", timeout=30)
    step("Hub login page", r.status_code == 200, f"HTTP {r.status_code}")
    form = {"username": USER, "password": "anything"}
    token = re.search(r'name="_xsrf"\s+value="([^"]+)"', r.text)
    if token:
        form["_xsrf"] = token.group(1)
    r = s.post(f"{base}/hub/login?next=%2Fhub%2Fhome", data=form, timeout=60)
    step("log in", r.status_code == 200 and "/hub/login" not in r.url,
         f"HTTP {r.status_code} at {r.url}")

    r = s.get(f"{base}/hub/spawn", timeout=60)
    step("ask the Hub to start the server", r.status_code == 200,
         f"HTTP {r.status_code} at {r.url}")

    t0 = time.time()
    version = None
    while time.time() - t0 < wait:
        r = s.get(f"{base}/user/{USER}/api", allow_redirects=False, timeout=30)
        if r.status_code == 200:
            try:
                version = r.json().get("version")
            except ValueError:
                version = None
            if version:
                break
        time.sleep(2)
    step("jupyterhub-singleuser came up behind the Hub", version is not None,
         f"jupyter_server {version}, {time.time() - t0:.0f} s after the request"
         if version else f"nothing after {wait} s")

    r = s.get(f"{base}/user/{USER}/lab", timeout=60)
    hops = " -> ".join(str(h.status_code) for h in r.history) or "none"
    through_hub = any("/hub/api/oauth2/authorize" in h.url for h in r.history)
    step("JupyterLab opens through the Hub's OAuth handshake",
         r.status_code == 200 and f"/user/{USER}/lab" in r.url
         and "jupyter-config-data" in r.text and through_hub,
         f"HTTP {r.status_code} at {r.url}; redirects {hops}")

    # The page is a shell: JupyterLab is the script it names and the extensions
    # its configuration lists. A server that answers the page and refuses those
    # shows the student a blank tab.
    config = json.loads(re.search(
        r'<script id="jupyter-config-data"[^>]*>(.*?)</script>', r.text, re.S).group(1))
    wanted = re.findall(r'<script[^>]*\ssrc="([^"]+)"', r.text)
    wanted += [f"{config['fullLabextensionsUrl']}/{ext['name']}/{ext['load']}"
               for ext in config.get("federated_extensions") or []]
    sizes, refused = [], []
    for path in wanted:
        got = s.get(base + path, timeout=60)
        if got.status_code == 200 and got.content:
            sizes.append(len(got.content))
        else:
            refused.append(f"HTTP {got.status_code} for {path}")
    step("JupyterLab's scripts load", bool(wanted) and not refused,
         "; ".join(refused) if refused else
         f"{len(sizes)} files, {sum(sizes) / 1e6:.1f} MB" if wanted else
         "the page names no script")

    r = s.get(f"{base}/user/{USER}/api/status", timeout=30)
    step("authenticated API call", r.status_code == 200 and "started" in r.text,
         f"HTTP {r.status_code}")

    xsrf = next((c.value for c in s.cookies
                 if c.name == "_xsrf" and c.path.startswith(f"/user/{USER}")),
                None)
    headers = {"X-XSRFToken": xsrf} if xsrf else {}

    def start_kernel():
        return s.post(f"{base}/user/{USER}/api/kernels", json={"name": "python3"},
                      headers=headers, timeout=60)

    def stop_kernel(kernel_id):
        s.delete(f"{base}/user/{USER}/api/kernels/{kernel_id}", headers=headers,
                 timeout=60)

    r = start_kernel()
    step("start a Python kernel", r.status_code == 201, f"HTTP {r.status_code}")
    kernel_id = r.json()["id"]
    status, printed = run_cell(base, s, kernel_id, cell)
    step("run a cell over the websocket", status == "ok", outcome(status, printed))
    stop_kernel(kernel_id)

    # The same again, many times, with a cell that takes no time: what is
    # tested is the kernel's start, and each kernel is sent its cell at once.
    slowest = 0.0
    for n in range(1, kernels + 1):
        t0 = time.time()
        r = start_kernel()
        if r.status_code != 201:
            step(f"kernel {n} of {kernels} starts", False, f"HTTP {r.status_code}")
        kernel_id = r.json()["id"]
        status, printed = run_cell(base, s, kernel_id, "print(6 * 7)", timeout=60)
        if (status, printed) != ("ok", "42"):
            step(f"kernel {n} of {kernels} runs the cell it is sent as it starts",
                 False, outcome(status, printed))
        slowest = max(slowest, time.time() - t0)
        stop_kernel(kernel_id)
    if kernels:
        step(f"{kernels} more kernels each ran the cell they were sent as they started",
             True, f"the slowest took {slowest:.1f} s")

    r = s.get(f"{base}/user/{USER}/git-pull",
              params={"repo": "https://github.com/EarthByte/Geodynamics-pyGMT-tutorials"},
              timeout=30)
    step("nbgitpuller answers", r.status_code == 200 and "git" in r.text.lower(),
         f"HTTP {r.status_code}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hub", required=True,
                    help="JupyterHub version to run as the Hub, e.g. 5.6.0")
    ap.add_argument("--port", type=int, default=18000,
                    help="first of three consecutive local ports to use")
    ap.add_argument("--wait", type=int, default=180,
                    help="seconds to wait for the server to start")
    ap.add_argument("--cell", default=(
        "import firedrake, gadopt, pygmt\n"
        "from importlib.metadata import version\n"
        "print('firedrake', version('firedrake'), '| gadopt', "
        "version('gadopt'), '| pygmt', version('pygmt'))"),
        help="code to run in the kernel")
    ap.add_argument("--kernels", type=int, default=150,
                    help="further kernels to start, each sent a cell at once "
                         "(default 150; 0 for a quick look)")
    ap.add_argument("--hub-requires", action="append", default=[],
                    metavar="REQUIREMENT",
                    help="extra requirement for the Hub's environment, for an "
                         "old Hub that needs old dependencies (repeatable), "
                         "e.g. 'sqlalchemy<2'")
    ap.add_argument("--keep", action="store_true",
                    help="keep the work directory (logs, database)")
    args = ap.parse_args()

    if os.geteuid() == 0:
        sys.exit("run this as the image's notebook user, not as root: "
                 "Jupyter refuses to start as root, and a BinderHub never does")
    singleuser = shutil.which("jupyterhub-singleuser")
    if not singleuser:
        sys.exit("FAILED: no jupyterhub-singleuser on PATH -- this image cannot "
                 "start on a BinderHub (is jupyterhub installed?)")
    import jupyterhub
    log(f"image: jupyterhub-singleuser {jupyterhub.__version__} at {singleuser}")

    work = tempfile.mkdtemp(prefix="hub-launch-")
    venv = os.path.join(work, "hub-env")
    log(f"Hub {args.hub}: installing into {venv} ...")
    hub_version = make_hub_env(venv, args.hub, args.hub_requires)

    public, api, hub = args.port, args.port + 1, args.port + 81
    with open(os.path.join(work, "jupyterhub_config.py"), "w") as f:
        f.write(CONFIG.format(work=work, venv=venv, singleuser=singleuser,
                              public=public, api=api, hub=hub))
    hub_log = open(os.path.join(work, "hub.log"), "w")
    proc = subprocess.Popen(
        [f"{venv}/bin/jupyterhub", "-f", "jupyterhub_config.py"],
        cwd=work, stdout=hub_log, stderr=subprocess.STDOUT,
        start_new_session=True)
    base = f"http://127.0.0.1:{public}"
    ok = False
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            if proc.poll() is not None:
                raise Failed("the Hub exited while starting")
            try:
                if requests.get(f"{base}/hub/api/", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise Failed("the Hub did not answer within 90 s")
        log(f"Hub {hub_version} is up; image's single-user server is "
            f"{jupyterhub.__version__}")
        browse(base, args.cell, args.wait, args.kernels)
        ok = True
    except Failed as exc:
        log(f"FAILED: {exc}")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        hub_log.close()
        text = open(os.path.join(work, "hub.log")).read()
        notes = [ln for ln in text.splitlines()
                 if "jupyterhub version" in ln and "!=" in ln]
        if notes:
            log("  note from the server log: " + notes[0].split("] ", 1)[-1])
        if not ok:
            log("---- last lines of the Hub and server log ----")
            log("\n".join(text.splitlines()[-40:]))
        if args.keep or not ok:
            log(f"work directory kept: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    log(f"RESULT: Hub {hub_version} + image's jupyterhub-singleuser "
        f"{jupyterhub.__version__}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
