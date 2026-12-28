"""Scheduler, edge and deploy-gate tests against real llama-swap and Caddy binaries (see run.sh).

Each case starts a fresh llama-swap (config.yaml: fake upstreams, the production slot layout) on
127.0.0.1:19293 behind the real edge (docker/edge/Caddyfile) on :19292, drives it over HTTP, and
checks the upstream event log. The guarantees under test: work in progress is never interrupted
(not by swaps, TTLs or deploys), waiting LLM requests still get the card between jobs, raw
ComfyUI stays off the LAN, and a deploy happens only once nothing is in flight.

Usage: python3 run.py <llama-swap binary> <caddy binary> [case ...]
"""
import http.client as httpclient
import http.server as httpserver
import base64
import functools
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

SIM = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(SIM))
EDGE_PORT, LS_PORT, MINERU_PORT, HOOK_PORT, GQ_PORT = 19292, 19293, 19294, 19400, 19401
BASE = f"http://127.0.0.1:{EDGE_PORT}"          # clients go through the edge
DIRECT = f"http://127.0.0.1:{LS_PORT}"          # llama-swap itself
EVENTS = os.path.join(SIM, "events.log")
STATE = os.path.join(SIM, "state")              # the edge's /state (drain flag)
FLAG = os.path.join(STATE, "drain")
KEY = "sk-simtest"          # the API key the apiKeys cases run llama-swap with
# Browser login for the ComfyUI paths at the edge. Hash of BASIC_PW, generated with
# `caddy hash-password`; a test credential, not a secret.
BASIC_USER, BASIC_PW = "comfyui", "testpw123"
BASIC_HASH = "$2a$14$P4zvKS0N3fkeg/AQPf2lCegYyert4N0VP8T5NwRE54tXPL1jHNaHG"


# --- plumbing ---------------------------------------------------------------------------------

def http(method, path, body=None, headers=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def http_from(src_ip, method, path, body=None, headers=None):
    """Like http() but from another local source address, to play a LAN client for the edge
    (127.0.0.2 is not in the edge's 127.0.0.1/32 loopback allowance)."""
    conn = httpclient.HTTPConnection("127.0.0.1", EDGE_PORT, timeout=30,
                                      source_address=(src_ip, 0))
    conn.request(method, path, body=json.dumps(body) if body is not None else None,
                 headers={"Content-Type": "application/json", **(headers or {})})
    r = conn.getresponse()
    return r.status, r.read()


class Webhook(threading.Thread):
    """Fake Portainer webhook: records call times; optionally 'deploys' by rewriting the
    running-digest file, as a real redeploy would change the running image."""

    def __init__(self, on_call=None):
        super().__init__(daemon=True)
        self.calls, hook = [], self

        class H(httpserver.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                hook.calls.append(time.time())
                if on_call:
                    on_call()
                self.send_response(204)
                self.end_headers()

        self.server = httpserver.ThreadingHTTPServer(("127.0.0.1", HOOK_PORT), H)

    def run(self):
        self.server.serve_forever()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Sim:
    def __init__(self, binary, caddy):
        self.binary, self.caddy = binary, caddy
        self.proc = self.edge = self.gate = None
        self.results = {}

    def start(self, api_key="", gq=True):
        """api_key: run llama-swap with `apiKeys: [key]` and give the edge the same key, as
        production does once keys are enabled. Empty = no keys, llama-swap is default-allow.
        gq=False: `booking.enabled: false`, llama-swap never calls gq."""
        if os.path.exists(EVENTS):
            os.remove(EVENTS)
        subprocess.run(["rm", "-rf", STATE], check=True)
        os.makedirs(STATE)
        self.api_key = api_key
        config = "config.yaml"
        if api_key or not gq:
            # Same config, with apiKeys prepended or gq turned off. Kept generated rather than a
            # second checked-in file so the two can never drift.
            config = os.path.join(STATE, "config-variant.yaml")
            with open(os.path.join(SIM, "config.yaml")) as f:
                body = f.read()
            if not gq:
                check("  enabled: true" in body, "tests/sim/config.yaml lost booking.enabled")
                body = body.replace("  enabled: true", "  enabled: false", 1)
            with open(config, "w") as f:
                f.write((f"apiKeys:\n  - \"{api_key}\"\n" if api_key else "") + body)
        # The hold inherits this from llama-swap's environment, as production's bare
        # `docker run -e LLAMASWAP_API_KEY` does.
        env = dict(os.environ, SIM_EVENTS=EVENTS, LLAMASWAP_API_KEY=api_key)
        # Own session: llama-swap signals its whole process group on shutdown.
        self.proc = subprocess.Popen(
            [self.binary, "--config", config, "--listen", f"127.0.0.1:{LS_PORT}"],
            cwd=SIM, env=env, start_new_session=True,
            stdout=open(os.path.join(SIM, "llama-swap.log"), "w"), stderr=subprocess.STDOUT)
        edge_env = dict(os.environ, EDGE_LISTEN=f":{EDGE_PORT}",
                        EDGE_MINERU_LISTEN=f":{MINERU_PORT}",
                        EDGE_UPSTREAM=f"127.0.0.1:{LS_PORT}", EDGE_STATE=STATE,
                        LLAMASWAP_API_KEY=api_key,
                        EDGE_COMFYUI_USER=BASIC_USER, EDGE_COMFYUI_BCRYPT=BASIC_HASH)
        self.edge = subprocess.Popen(
            [self.caddy, "run", "--adapter", "caddyfile",
             "--config", os.path.join(REPO, "docker", "edge", "Caddyfile")],
            cwd=SIM, env=edge_env, start_new_session=True,
            stdout=open(os.path.join(SIM, "edge.log"), "w"), stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                if http("GET", "/health", timeout=1)[0] == 200:
                    self.t0 = time.time()
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError("llama-swap or the edge did not start")

    def start_gate(self, latest, running, **env):
        """Run the real scripts/deploy-gate.py with digests from files and a fake webhook."""
        self.latest_file = os.path.join(STATE, "latest")
        self.running_file = os.path.join(STATE, "running")
        self.pull_file = os.path.join(STATE, "pulls")
        for path, value in ((self.latest_file, latest), (self.running_file, running)):
            with open(path, "w") as f:
                f.write(value)
        gate_env = dict(os.environ, LLAMASWAP_URL=DIRECT, DRAIN_FLAG=FLAG,
                        LATEST_DIGEST_CMD=f"cat {self.latest_file}",
                        RUNNING_DIGEST_CMD=f"cat {self.running_file}",
                        PULL_IMAGES="img/llama-swap:latest,img/edge:latest",
                        PULL_CMD=f"date +%s.%N >> {self.pull_file}; echo pulled",
                        PORTAINER_WEBHOOK_URL=f"http://127.0.0.1:{HOOK_PORT}/hook",
                        POLL_S="1", STABLE_S="2", DRAIN_MAX_S="600",
                        RETRY_AFTER_ABORT_S="600", DEPLOY_WAIT_S="5")
        gate_env.update({k: str(v) for k, v in env.items()})
        self.gate_log = os.path.join(SIM, "gate.log")
        self.gate = subprocess.Popen(
            [sys.executable, os.path.join(REPO, "scripts", "deploy-gate.py")],
            env=gate_env, stdout=open(self.gate_log, "w"), stderr=subprocess.STDOUT)

    def gate_output(self):
        with open(self.gate_log) as f:
            return f.read()

    def pulls(self):
        """Timestamps of the gate's image pulls (PULL_CMD appends one line each)."""
        try:
            with open(self.pull_file) as f:
                return [float(line) for line in f if line.strip()]
        except FileNotFoundError:
            return []

    def stop(self):
        for p in (self.gate, self.edge):
            if p and p.poll() is None:
                p.terminate()
                p.wait(10)
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(40)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        subprocess.run(["pkill", "-f", "[f]ake_(llm|comfy|mineru)[.]py"], check=False)
        time.sleep(0.3)

    # requests, each recorded as results[tag] = (start, end, status)
    def llm(self, model, tag, secs):
        def go():
            s = time.time()
            st, _ = http("POST", "/v1/chat/completions",
                         {"model": model, "tag": tag, "sleep": secs, "messages": []})
            self.results[tag] = (s, time.time(), st)
        t = threading.Thread(target=go)
        t.start()
        return t

    def prompt(self, inst, tag, secs, stuck=False, ack=False):
        q = f"/upstream/{inst}/prompt?tag={tag}&secs={secs}" + ("&stuck=1" if stuck else "")
        st, body = http("POST", q, headers={"X-Hold-Ack": "1"} if ack else None)
        self.results[tag] = (time.time(), None, st)
        return st, body

    def wait_job(self, inst, tag, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            st, body = http("GET", f"/upstream/{inst}/job/{tag}")
            if st == 200 and json.loads(body)["state"] == "done":
                return
            time.sleep(0.5)
        raise AssertionError(f"job {tag} on {inst} did not finish")

    def ack(self, inst):
        return http("POST", f"/upstream/{inst}/comfyui-hold/ack")[0]

    # event log
    def events(self):
        if not os.path.exists(EVENTS):
            return []
        out = []
        with open(EVENTS) as f:
            for line in f:
                # The fakes append while we read, so the last line can be half-written.
                if line.endswith("\n"):
                    out.append(json.loads(line))
        return out

    def at(self, model, event, tag=""):
        """Time of the first matching event, or None."""
        for e in self.events():
            if e["model"] == model and e["event"] == event and (not tag or e["tag"] == tag):
                return e["t"]
        return None

    def dump(self):
        for e in self.events():
            print(f"      {e['t'] - self.t0:6.2f} {e['model']:<11} {e['event']:<9} {e['tag']}")
        for tag, (s, e, st) in sorted(self.results.items(), key=lambda kv: kv[1][0]):
            end = f"{e - self.t0:6.2f}" if e else "     -"
            print(f"      req {tag:<8} {s - self.t0:6.2f} -> {end} http={st}")


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def before(a, b):
    return a is not None and (b is None or a <= b)


# --- cases ------------------------------------------------------------------------------------

def case_render_outlives_ttl(sim):
    """A render longer than the TTL is not unloaded; it unloads TTL after the queue empties."""
    check(sim.prompt("a4.comfyui", "J", 6)[0] == 200, "/prompt failed")
    time.sleep(11)
    end, stop = sim.at("a4.comfyui", "job_end", "J"), sim.at("a4.comfyui", "stopped")
    check(end is not None, "job never finished")
    check(before(end, stop), "a4.comfyui was stopped before the job finished")
    check(stop is not None and stop - end >= 2.5, "not unloaded ~TTL after the job")


def case_no_gap_at_submit(sim):
    """An LLM request 50 ms after /prompt returns still waits for the render."""
    check(sim.prompt("c2.comfyui", "J", 4)[0] == 200, "/prompt failed")
    time.sleep(0.05)
    sim.llm("c2.llm", "L", 1).join(30)
    end = sim.at("c2.comfyui", "job_end", "J")
    check(before(end, sim.at("c2.comfyui", "stopped")), "c2.comfyui stopped mid-render")
    check(before(end, sim.at("c2.llm", "begin", "L")), "LLM started before the render ended")
    check(sim.results["L"][2] == 200, "LLM request failed")


HANDOFF_S = 1.0  # media-gateway's pause between ack and its next job on the same instance


def case_gateway_sequence(sim):
    """Gateway pattern (ack after collecting, then a hand-off pause): a waiting LLM gets c2
    between two jobs. The pause is required: llama-swap serves a request for the loaded model
    ahead of a pending swap, so a next /prompt sent right after the ack would win the race."""
    def gateway():
        for tag in ("J1", "J2"):
            sim.prompt("c2.comfyui", tag, 3, ack=True)
            sim.wait_job("c2.comfyui", tag)
            http("GET", f"/upstream/c2.comfyui/job/{tag}")  # "fetch results" while held
            sim.ack("c2.comfyui")
            time.sleep(HANDOFF_S)
    g = threading.Thread(target=gateway)
    g.start()
    time.sleep(1)
    sim.llm("c2.llm", "L", 1).join(60)
    g.join(60)
    j1, j2 = sim.at("c2.comfyui", "job_end", "J1"), sim.at("c2.comfyui", "job_begin", "J2")
    llm = sim.at("c2.llm", "begin", "L")
    check(before(j1, llm) and before(llm, j2), "LLM did not run between J1 and J2")
    check(sim.at("c2.comfyui", "job_end", "J2") is not None, "J2 did not finish")


def case_results_kept_until_ack(sim):
    """With X-Hold-Ack, a finished job keeps ComfyUI loaded until acked (results not lost)."""
    sim.prompt("c2.comfyui", "J", 2, ack=True)
    time.sleep(0.5)
    sim.llm("c2.llm", "L", 1)
    sim.wait_job("c2.comfyui", "J")
    time.sleep(1.5)  # job done, not acked yet: the LLM must still be waiting
    check(sim.at("c2.llm", "begin", "L") is None, "LLM evicted ComfyUI before the ack")
    st, body = http("GET", "/upstream/c2.comfyui/job/J")
    check(st == 200 and json.loads(body)["state"] == "done", "results not reachable before ack")
    check(sim.ack("c2.comfyui") == 200, "ack failed")
    time.sleep(3)
    check(sim.at("c2.llm", "begin", "L") is not None, "LLM did not run after the ack")


def case_ack_timeout(sim):
    """A client that never acks can't hold the card: released after ack_timeout (3 s)."""
    sim.prompt("c2.comfyui", "J", 1, ack=True)
    time.sleep(0.3)
    sim.llm("c2.llm", "L", 1).join(30)
    end, llm = sim.at("c2.comfyui", "job_end", "J"), sim.at("c2.llm", "begin", "L")
    check(llm is not None and llm - end >= 2.5, "released before the ack timeout")


def case_wholebox_waits(sim):
    """A whole-box request waits for the c2 render; the a4 render continues untouched."""
    sim.prompt("c2.comfyui", "C", 4)
    sim.prompt("a4.comfyui", "A", 7)
    time.sleep(1)
    sim.llm("wholebox", "W", 1).join(30)
    time.sleep(4)
    check(before(sim.at("c2.comfyui", "job_end", "C"), sim.at("wholebox", "begin", "W")),
          "whole-box started before the c2 render ended")
    check(before(sim.at("a4.comfyui", "job_end", "A"), sim.at("a4.comfyui", "stopped")),
          "a4 render was interrupted")


def case_watchdog(sim):
    """A stuck job (no progress) releases the hold after stall_s (3 s); the LLM then runs."""
    sim.prompt("c2.comfyui", "S", 30, stuck=True)
    time.sleep(0.5)
    sim.llm("c2.llm", "L", 1).join(30)
    llm = sim.at("c2.llm", "begin", "L")
    check(llm is not None and 2.5 <= llm - sim.results["S"][0] <= 10,
          "watchdog did not release the stuck job's hold in time")


def case_llamaswap_unreachable(sim):
    """If the hold can't open, /prompt answers 503 and nothing is queued."""
    port = 19399
    env = dict(os.environ, SIM_EVENTS=EVENTS, HOLD_MODEL_ID="orphan",
               LLAMASWAP_URL="http://127.0.0.1:1", HOLD_OPEN_TIMEOUT_S="2")
    p = subprocess.Popen([sys.executable, "fake_comfy.py", str(port)], cwd=SIM, env=env)
    try:
        time.sleep(1.5)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/prompt?tag=X&secs=1", method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        check(code == 503, f"expected 503, got {code}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/comfyui-hold/status") as r:
            status = json.load(r)
        check(status["tasks_remaining"] == 0, "job was queued without a hold")
        check(status["errors"] >= 1, "hold failure not recorded")
    finally:
        p.terminate()


def case_prompt_during_pending_swap(sim):
    """A second job arriving while an LLM waits: no deadlock, everything finishes."""
    sim.prompt("c2.comfyui", "A", 3)
    time.sleep(0.5)
    t = sim.llm("c2.llm", "L", 1)
    time.sleep(1)
    check(sim.prompt("c2.comfyui", "B", 2)[0] == 200, "second /prompt failed")
    t.join(30)
    b = sim.at("c2.comfyui", "job_end", "B")
    check(b is not None, "B did not finish")
    check(before(b, sim.at("c2.llm", "begin", "L")), "LLM interrupted the queued work")
    check(sim.results["L"][2] == 200, "LLM request failed")


def case_edge_without_llamaswap_keys(sim):
    """Even with no apiKeys configured, the edge still gates ComfyUI from the LAN with its own
    Basic login -- that protection does not depend on llama-swap's config. LLM paths stay open,
    and loopback is unaffected."""
    basic = base64.b64encode(f"{BASIC_USER}:{BASIC_PW}".encode()).decode()
    st, _ = http_from("127.0.0.2", "GET", "/upstream/a4.comfyui/system_stats")
    check(st == 401, f"LAN ComfyUI without credentials got {st}, expected a 401 challenge")
    st, _ = http_from("127.0.0.2", "GET", "/upstream/a4.comfyui/system_stats",
                      headers={"Authorization": f"Basic {basic}"})
    check(st == 200, f"LAN ComfyUI with credentials got {st}, expected 200")
    # LLMs are not gated by the edge; with no apiKeys they are open, as before.
    st, _ = http_from("127.0.0.2", "POST", "/v1/chat/completions",
                      {"model": "c0.llm", "tag": "L", "sleep": 0, "messages": []})
    check(st == 200, f"LAN LLM request got {st}")
    st, _ = http("GET", "/upstream/a4.comfyui/system_stats")
    check(st == 200, f"loopback request to ComfyUI got {st}")


def case_edge_drain(sim):
    """Drain flag: new work gets 503 + Retry-After; reads, /api and acks pass; in-flight finishes."""
    sim.prompt("a4.comfyui", "J", 1, ack=True)
    long_llm = sim.llm("c0.llm", "L1", 4)
    time.sleep(1)
    open(FLAG, "w").close()
    req = urllib.request.Request(BASE + "/v1/chat/completions", method="POST",
                                 data=json.dumps({"model": "c2.llm", "messages": []}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
        check(False, "new work was accepted during a drain")
    except urllib.error.HTTPError as e:
        check(e.code == 503 and e.headers.get("Retry-After") == "60",
              f"expected 503 + Retry-After 60, got {e.code} {e.headers.get('Retry-After')}")
    check(http("GET", "/running")[0] == 200, "GET /running refused during a drain")
    check(sim.prompt("a4.comfyui", "K", 1)[0] == 503, "/prompt accepted during a drain")
    sim.wait_job("a4.comfyui", "J")
    check(sim.ack("a4.comfyui") == 200, "ack refused during a drain")
    long_llm.join(30)
    check(sim.results["L1"][2] == 200, "the in-flight LLM request was cut by the drain")


def case_gate_waits_for_work(sim):
    """A new image during a render + LLM request: drain at once, deploy only after all is done."""
    hook = Webhook(on_call=lambda: open(sim.running_file, "w").write("sha256:new"))
    hook.start()
    try:
        sim.start_gate(latest="sha256:old", running="sha256:old")
        time.sleep(2)
        sim.prompt("c2.comfyui", "J", 4, ack=True)
        sim.llm("c0.llm", "L", 6)
        time.sleep(0.5)
        with open(sim.latest_file, "w") as f:
            f.write("sha256:new")
        t_new = time.time()
        for _ in range(30):
            if os.path.exists(FLAG):
                break
            time.sleep(0.2)
        check(os.path.exists(FLAG) and time.time() - t_new < 4, "drain flag not set promptly")
        sim.wait_job("c2.comfyui", "J")
        time.sleep(1)
        check(not hook.calls, "deployed while a job waited for its ack")
        t_ack = time.time()
        sim.ack("c2.comfyui")
        for _ in range(60):
            if hook.calls:
                break
            time.sleep(0.5)
        check(len(hook.calls) == 1, f"webhook called {len(hook.calls)} times, expected 1")
        pulls = sim.pulls()
        check(len(pulls) == 2, f"pulled {len(pulls)} image(s), expected 2 (Portainer CE)")
        check(max(pulls) < hook.calls[0], "pulled after the webhook, so it would redeploy the old image")
        llm_end = sim.results["L"][1]
        check(sim.results["L"][2] == 200, "the LLM request was cut")
        check(hook.calls[0] >= max(t_ack, llm_end) + 2, "deployed before the stable-idle window")
        for _ in range(40):
            if not os.path.exists(FLAG):
                break
            time.sleep(0.5)
        check(not os.path.exists(FLAG), "drain flag not cleared after the deploy")
    finally:
        hook.close()


def case_gate_abort(sim):
    """Work that outlasts DRAIN_MAX_S: no deploy, flag cleared, postponement logged."""
    hook = Webhook()
    hook.start()
    try:
        sim.start_gate(latest="sha256:new", running="sha256:old", DRAIN_MAX_S=4)
        sim.prompt("a4.comfyui", "LONG", 15)
        time.sleep(9)
        check(not hook.calls, "deployed while work was in flight")
        check(not os.path.exists(FLAG), "drain flag left set after giving up")
        check("deploy postponed" in sim.gate_output(), "postponement not logged")
        check(sim.at("a4.comfyui", "stopped") is None, "the long job was interrupted")
    finally:
        hook.close()


def case_gate_startup_clears_flag(sim):
    """A drain flag left by a previous gate is cleared when the gate starts."""
    open(FLAG, "w").close()
    sim.start_gate(latest="sha256:same", running="sha256:same")
    for _ in range(30):
        if not os.path.exists(FLAG):
            break
        time.sleep(0.2)
    check(not os.path.exists(FLAG), "stale drain flag not cleared on startup")


def case_gate_deploy_no_effect(sim):
    """A deploy that doesn't take effect (Portainer CE reusing a cached image): the gate backs
    off instead of draining again on the next poll."""
    hook = Webhook()          # answers 204 but never changes the running digest
    hook.start()
    try:
        sim.start_gate(latest="sha256:new", running="sha256:old",
                       DEPLOY_WAIT_S=4, RETRY_AFTER_ABORT_S=30)
        for _ in range(60):
            if hook.calls:
                break
            time.sleep(0.5)
        check(len(hook.calls) == 1, f"webhook called {len(hook.calls)} times, expected 1")
        for _ in range(40):
            if "no redeploy observed" in sim.gate_output():
                break
            time.sleep(0.5)
        check("no redeploy observed" in sim.gate_output(), "an ineffective deploy was not logged")
        check(not os.path.exists(FLAG), "drain flag left set after an ineffective deploy")
        # The backoff: without it the main loop would see the digests still differ and drain again.
        time.sleep(8)
        check(len(hook.calls) == 1, f"redeployed {len(hook.calls)} times: the gate is looping")
        check(not os.path.exists(FLAG), "the gate drained again instead of backing off")
    finally:
        hook.close()


def case_gate_no_webhook_no_drain(sim):
    """Without PORTAINER_WEBHOOK_URL a new image must not drain: a drain 503s the whole box and
    could never end in a deploy."""
    sim.start_gate(latest="sha256:new", running="sha256:old", PORTAINER_WEBHOOK_URL="",
                   RETRY_AFTER_ABORT_S=30)
    for _ in range(40):
        if "not deploying" in sim.gate_output():
            break
        time.sleep(0.5)
    check("not deploying" in sim.gate_output(), "a new image without a webhook was not logged")
    check(not os.path.exists(FLAG), "drained although no deploy was possible")
    check(not sim.pulls(), "pulled images although no deploy was possible")
    st, _ = http("POST", "/v1/chat/completions",
                 {"model": "c0.llm", "tag": "N", "sleep": 1, "messages": []})
    check(st == 200, f"new work got {st}: the edge is draining although no deploy was possible")


def case_api_key_lan(sim):
    """With apiKeys on: a LAN client needs the key for ComfyUI and for the LLMs; only /health
    is exempt. The edge does not inject for non-loopback sources."""
    K = {"Authorization": f"Bearer {KEY}"}
    st, _ = http_from("127.0.0.2", "GET", "/upstream/a4.comfyui/system_stats")
    check(st == 401, f"LAN ComfyUI without a key got {st}, expected 401")
    st, _ = http_from("127.0.0.2", "GET", "/upstream/a4.comfyui/system_stats",
                      headers={"Authorization": "Bearer wrong"})
    check(st == 401, f"LAN ComfyUI with a wrong key got {st}, expected 401")
    st, _ = http_from("127.0.0.2", "GET", "/upstream/a4.comfyui/system_stats", headers=K)
    check(st == 200, f"LAN ComfyUI with the right key got {st}, expected 200")
    st, _ = http_from("127.0.0.2", "POST", "/v1/chat/completions",
                      {"model": "c0.llm", "tag": "L1", "sleep": 0, "messages": []})
    check(st == 401, f"LAN LLM without a key got {st}, expected 401")
    st, _ = http_from("127.0.0.2", "POST", "/v1/chat/completions",
                      {"model": "c0.llm", "tag": "L2", "sleep": 0, "messages": []}, headers=K)
    check(st == 200, f"LAN LLM with the key got {st}, expected 200")
    st, _ = http_from("127.0.0.2", "GET", "/health")
    check(st == 200, f"/health needed a key ({st}); healthchecks would fail")


def case_browser_basic_auth(sim):
    """A browser on the LAN logs in with HTTP Basic, and the edge swaps it for the API key.
    No SSH tunnel and no trusted IPs. API clients that already send a bearer token are not
    challenged, and Basic must not open anything but ComfyUI."""
    basic = base64.b64encode(f"{BASIC_USER}:{BASIC_PW}".encode()).decode()
    OK = {"Authorization": f"Basic {basic}"}
    BAD = {"Authorization": "Basic " + base64.b64encode(b"comfyui:wrong").decode()}
    U = "/upstream/a4.comfyui/system_stats"

    st, _ = http_from("127.0.0.2", "GET", U)
    check(st == 401, f"LAN browser without credentials got {st}, expected a 401 challenge")
    st, _ = http_from("127.0.0.2", "GET", U, headers=BAD)
    check(st == 401, f"LAN browser with wrong credentials got {st}, expected 401")
    st, _ = http_from("127.0.0.2", "GET", U, headers=OK)
    check(st == 200, f"LAN browser with correct credentials got {st}, expected 200")

    # An API client's own bearer token must pass through untouched, not be challenged.
    st, _ = http_from("127.0.0.2", "GET", U, headers={"Authorization": f"Bearer {KEY}"})
    check(st == 200, f"LAN API client with a bearer token got {st}, expected 200")
    st, _ = http_from("127.0.0.2", "GET", U, headers={"Authorization": "Bearer wrong"})
    check(st == 401, f"LAN API client with a bad bearer token got {st}, expected 401")

    # The browser login is for ComfyUI only: it must not unlock the LLM endpoints.
    st, _ = http_from("127.0.0.2", "GET", "/v1/models", headers=OK)
    check(st == 401, f"Basic credentials opened /v1/models ({st}) -- they must not")
    st, _ = http_from("127.0.0.2", "GET", "/v1/models")
    check(st == 401, f"LAN /v1/models without a key got {st}, expected 401")


def case_api_key_browser_ui(sim):
    """With apiKeys on, the ComfyUI UI must still work in a browser over the SSH tunnel: a
    browser cannot send a bearer token, so the edge injects it for loopback."""
    st, _ = http("GET", "/upstream/a4.comfyui/system_stats")
    check(st == 200, f"loopback ComfyUI without a header got {st}: the edge did not inject")
    st, _ = http("GET", "/upstream/a4.comfyui/comfyui-hold/status")
    check(st == 200, f"loopback hold status got {st}")
    # A loopback LLM call is NOT injected (only ComfyUI paths are), so it still needs the key.
    st, _ = http("POST", "/v1/chat/completions",
                 {"model": "c0.llm", "tag": "LB", "sleep": 0, "messages": []})
    check(st == 401, f"loopback LLM without a key got {st}: injection is too broad")


def case_api_key_hold_still_opens(sim):
    """The one that matters: with apiKeys on, the hold can still authenticate to llama-swap.
    If it could not, /prompt would answer 503 and nothing would protect work in progress."""
    st, _ = sim.prompt("a4.comfyui", "J", 3, ack=True)
    check(st == 200, f"/prompt got {st} with keys on: the hold could not open")
    for _ in range(40):
        st, body = http("GET", "/upstream/a4.comfyui/comfyui-hold/status")
        if st == 200 and json.loads(body).get("open"):
            break
        time.sleep(0.25)
    check(json.loads(body).get("open"), f"the hold never opened with keys on: {body!r}")
    sim.wait_job("a4.comfyui", "J")
    check(sim.ack("a4.comfyui") == 200, "ack refused with keys on")
    check(sim.at("a4.comfyui", "stopped") is None, "the job was interrupted")


def mineru(method, path, body=None, headers=None, placed=False):
    """A LAN client of the edge's MinerU port. http.client sends the path verbatim. With placed=True,
    also returns the X-Placed-Model header: the MinerU entry, and so the card, that answered."""
    conn = httpclient.HTTPConnection("127.0.0.1", MINERU_PORT, timeout=60,
                                      source_address=("127.0.0.2", 0))
    conn.request(method, path, body=body, headers=headers or {})
    r = conn.getresponse()
    if placed:
        return r.status, r.read(), r.getheader("X-Placed-Model")
    return r.status, r.read()


def case_mineru_health_does_not_load(sim):
    """Readiness probes must not load MinerU, or a polling client would keep the card occupied."""
    for _ in range(3):
        st, _ = mineru("GET", "/health")
        check(st == 200, f"/health got {st}")
    check(sim.at("a2.mineru", "started") is None, "/health loaded MinerU")


def case_mineru_sync_outlives_ttl(sim):
    """/file_parse: loads on request, takes a large upload without a key, is not unloaded while a
    parse runs longer than the TTL, leaves the LLMs alone, and unloads once idle."""
    sim.llm("c0.llm", "C0", 0).join()
    sim.llm("c2.llm", "C2", 0).join()
    size = 150 * 1024 * 1024
    st, body = mineru("POST", "/file_parse", b"x" * size, {"X-Secs": "8"})
    check(st == 200, f"/file_parse got {st}: {body[:200]!r}")
    check(json.loads(body)["bytes"] == size, "the upload was truncated")
    check(sim.at("a2.mineru", "stopped") is None, "MinerU was unloaded under a parse")
    for m in ("c0.llm", "c2.llm"):
        check(sim.at(m, "stopped") is None, f"loading MinerU evicted {m}")
    time.sleep(7)
    check(sim.at("a2.mineru", "stopped") is not None, "MinerU did not unload when idle")


def case_mineru_wholebox_coexists(sim):
    """A model that owns both 3090s must not evict MinerU, whose background tasks are invisible."""
    st, _ = mineru("POST", "/tasks", b"x", {"X-Secs": "1"})
    check(st == 202, f"/tasks got {st}")
    sim.llm("wholebox", "W", 0).join()
    check(sim.results["W"][2] == 200, "the whole-box request failed")
    stop, end = sim.at("a2.mineru", "stopped"), sim.at("a2.mineru", "end")
    check(stop is None or (end and end < stop), "the whole-box model evicted MinerU mid-task")


def case_mineru_async_polling(sim):
    """/tasks: polling keeps a background parse alive past the TTL, and the status URL MinerU
    returns is usable as it is."""
    st, body = mineru("POST", "/tasks", b"x", {"X-Secs": "8"})
    check(st == 202, f"/tasks got {st}")
    url = json.loads(body)["status_url"]
    prefix = f"http://127.0.0.1:{MINERU_PORT}"
    check(url.startswith(prefix + "/tasks/"), f"unusable status URL {url}")
    for _ in range(20):
        st, body = mineru("GET", url[len(prefix):])
        check(st == 200, f"poll got {st}: {body[:200]!r}")
        if json.loads(body)["status"] == "completed":
            break
        time.sleep(1)
    check(json.loads(body)["status"] == "completed", "the task never completed")
    check(sim.at("a2.mineru", "stopped") is None, "MinerU was unloaded under a polled task")


def case_mineru_port_is_narrow(sim):
    """The edge injects the API key on the MinerU port, so it must reach nothing but parsing. A
    redirect is fine: the client follows it on the same port, where it is a 404."""
    for path in ("/", "/docs", "/v1/models", "/running", "/api/events", "/upstream/c0.llm/",
                 "/tasks/../running", "/tasks/../../../running", "/tasks/..%2f..%2f..%2frunning",
                 "/tasks/%2e%2e/%2e%2e/%2e%2e/running", "//running", "/x/../running"):
        st, body = mineru("GET", path)
        check(st in (301, 307, 308, 404), f"{path} got {st}: {body[:120]!r}")
    st, body = mineru("POST", "/api/models/unload")
    check(st == 404, f"unload got {st}")
    check(sim.at("a2.mineru", "started") is None, "a refused path loaded MinerU")
    check(http_from("127.0.0.2", "GET", "/upstream/a2.mineru/health")[0] == 401,
          "the main port served MinerU without a key")


def case_mineru_drain(sim):
    """A draining deploy refuses new parses; polls and health still pass."""
    st, body = mineru("POST", "/tasks", b"x", {"X-Secs": "1"})
    tid = json.loads(body)["task_id"]
    open(FLAG, "w").close()
    st, _ = mineru("POST", "/file_parse", b"x")
    check(st == 503, f"a new parse during a drain got {st}, expected 503")
    check(mineru("GET", f"/tasks/{tid}")[0] == 200, "a poll was refused during a drain")
    check(mineru("GET", "/health")[0] == 200, "health failed during a drain")


class FakeGQ:
    """gq's /bookings, with long-polling. Only the booking cases start it; in all others llama-swap
    runs without gq, which must not change anything for c0./c2. ids."""
    def __init__(self):
        self.cond = threading.Condition()
        self.doc = {"version": 1, "bookings": [], "direct": [], "paused_gpus": [], "next_models": []}
        self.hits = 0
        outer = self

        class Handler(httpserver.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                q = dict(p.split("=") for p in self.path.partition("?")[2].split("&") if p)
                with outer.cond:
                    outer.hits += 1
                    if "after" in q:
                        outer.cond.wait_for(lambda: str(outer.doc["version"]) != q["after"],
                                            min(float(q["timeout"]), 5))
                    body = json.dumps(outer.doc).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass
        self.server = httpserver.ThreadingHTTPServer(("127.0.0.1", GQ_PORT), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def set(self, **fields):
        with self.cond:
            self.doc = {**self.doc, **fields, "version": self.doc["version"] + 1}
            self.cond.notify_all()
        time.sleep(0.6)       # llama-swap's long poll picks it up

    def close(self):
        with self.cond:
            self.doc = {**self.doc, "version": -1}
            self.cond.notify_all()
        self.server.shutdown()
        self.server.server_close()


def booking(bid, *models, key=None):
    return {"id": bid, "project": "p", "models": list(models), "services": [],
            "pass_sha256": hashlib.sha256(key.encode()).hexdigest() if key else None}


def with_gq(case):
    @functools.wraps(case)
    def run(sim):
        gq = FakeGQ()
        try:
            case(sim, gq)
        finally:
            gq.close()
    return run


def status(model, key=None):
    return http("POST", "/v1/chat/completions", {"model": model, "messages": []},
                {"Authorization": f"Bearer {key}"} if key else None)[0]


@with_gq
def case_place_uses_the_free_card(sim, gq):
    """Two projects ask for different models by plain name: each gets its own card."""
    threads = [sim.llm("llm", "one", 1), sim.llm("other", "two", 1)]
    for t in threads:
        t.join()
    check([sim.results[t][2] for t in ("one", "two")] == [200, 200], "a request failed")
    started = {e["model"] for e in sim.events() if e["event"] == "started"}
    check(len(started) == 2 and len({m[:2] for m in started}) == 2, f"not on two cards: {started}")
    check(not [e for e in sim.events() if e["event"] == "stopped"], "a model was evicted")
    check(status("llm") == 200 and status("other") == 200, "the second round failed")
    check(len([e for e in sim.events() if e["event"] == "started"]) == 2, "a model was loaded twice")


@with_gq
def case_place_never_evicts_a_booked_model(sim, gq):
    sim.llm("c0.llm", "a", 0).join()
    sim.llm("c2.llm", "b", 0).join()
    gq.set(bookings=[booking("1", "llm")])
    check(status("other") == 503, "expected 503 while both cards are booked")
    gq.set(bookings=[booking("1", "c0.llm")])
    sim.llm("other", "c", 0).join()
    check(sim.at("c2.other", "begin", "c"), "the unbooked card was not used")
    check(not sim.at("c0.llm", "stopped"), "the booked model was evicted")


@with_gq
def case_place_avoids_direct_jobs(sim, gq):
    gq.set(direct=[{"gpu": 1, "uuid": "GPU-c0", "id": "d", "exclusive": True}])
    sim.llm("other", "a", 0).join()
    check(sim.at("c2.other", "begin", "a"), "did not avoid the card of the direct job")


@with_gq
def case_release_unloads_after_the_last_request(sim, gq):
    gq.set(bookings=[booking("1", "llm")])
    t = sim.llm("llm", "long", 4)
    time.sleep(1.5)
    gq.set(bookings=[])
    t.join()
    check(sim.results["long"][2] == 200, "the running request was cut off")
    end = time.time() + 10
    while not sim.at("c0.llm", "stopped"):
        check(time.time() < end, "the model was not unloaded")
        time.sleep(0.1)
    check(sim.at("c0.llm", "stopped") >= sim.at("c0.llm", "end", "long"), "unloaded too early")


@with_gq
def case_pass_works_as_api_key(sim, gq):
    gq.set(bookings=[booking("1", "llm", key="gqp_secret")])
    check(status("llm", "gqp_secret") == 200, "the pass was refused")
    check(status("other", "gqp_secret") == 403, "the pass worked for a model it does not cover")
    check(status("llm", "gqp_wrong") == 403, "a wrong pass was accepted")
    check(http("POST", "/api/models/unload", {}, {"Authorization": "Bearer gqp_secret"})[0] == 401,
          "a pass worked for administration")
    check(status("other", KEY) == 200, "report mode refused a request without a booking")


@with_gq
def case_mineru_port_keeps_a_pass(sim, gq):
    """A client's gq pass reaches llama-swap through the MinerU port, so it can be checked; a client
    without one still gets the shared key, as before."""
    b = booking("1", key="gqp_secret"); b["services"] = ["mineru"]
    gq.set(bookings=[b])
    st, body = mineru("GET", "/tasks/00000000-0000-0000-0000-000000000000",
                      headers={"Authorization": "Bearer gqp_wrong"})
    check(st == 403, f"a wrong pass was not checked: {st} {body[:120]!r}")
    for h in ({"Authorization": "Bearer gqp_secret"}, {}, {"Authorization": "Bearer something"}):
        st, body = mineru("GET", "/tasks/00000000-0000-0000-0000-000000000000", headers=h)
        check(st not in (401, 403), f"{h} was refused: {st} {body[:120]!r}")


A2_JOB = {"gpu": 2, "uuid": "GPU-a2", "id": "d", "exclusive": False, "gb": 2}


@with_gq
def case_mineru_avoids_a_leased_card(sim, gq):
    """A gq lease holds memory on a2: MinerU loads on the free a4 instead, even though it would fit
    next to the lease. Once loaded there, it stays there, also when a2 is free again."""
    gq.set(direct=[A2_JOB])
    st, body, where = mineru("POST", "/file_parse", b"x", placed=True)
    check(st == 200, f"/file_parse got {st}: {body[:200]!r}")
    check(where == "a4.mineru", f"placed on {where}, expected a4.mineru")
    check(sim.at("a4.mineru", "begin", "parse"), "a4.mineru did not parse")
    gq.set(direct=[])
    st, body, where = mineru("POST", "/tasks", b"x", {"X-Secs": "1"}, placed=True)
    check(st == 202 and where == "a4.mineru", f"/tasks got {st} on {where}, expected a4.mineru")
    st, body, where = mineru("GET", f"/tasks/{json.loads(body)['task_id']}", placed=True)
    check(st == 200 and where == "a4.mineru", f"the poll got {st} on {where}")
    check(sim.at("a2.mineru", "started") is None, "a second copy loaded on a2")


@with_gq
def case_mineru_one_copy_at_a_time(sim, gq):
    """The matrix never runs two MinerU copies: asking for a2.mineru by id while a4.mineru is loaded
    swaps it over, and a4.mineru with an idle a4.comfyui evicts ComfyUI (they share the card)."""
    gq.set(direct=[A2_JOB])
    check(mineru("POST", "/file_parse", b"x")[0] == 200, "the first parse failed")
    check(sim.at("a4.mineru", "started"), "MinerU did not load on a4")
    gq.set(direct=[])
    st, _ = http("POST", "/upstream/a2.mineru/file_parse")
    check(st == 200, f"a2.mineru by id got {st}")
    stop, start = sim.at("a4.mineru", "stopped"), sim.at("a2.mineru", "started")
    check(before(stop, start) and stop is not None, "a4.mineru was not stopped before a2.mineru started")


@with_gq
def case_mineru_on_a4_finishes_before_comfyui(sim, gq):
    """MinerU on a4 shares the card with ComfyUI: a render request waits for the running parse, and
    only then evicts MinerU."""
    gq.set(direct=[A2_JOB])
    done = {}
    t = threading.Thread(target=lambda: done.update(r=mineru("POST", "/file_parse", b"x", {"X-Secs": "4"})))
    t.start()
    end = time.time() + 30
    while not sim.at("a4.mineru", "begin", "parse"):
        check(time.time() < end, "the parse never started on a4")
        time.sleep(0.1)
    sim.prompt("a4.comfyui", "R", 0)
    t.join()
    check(done["r"][0] == 200, f"the parse got {done['r'][0]}")
    stop, end_ = sim.at("a4.mineru", "stopped"), sim.at("a4.mineru", "end", "parse")
    check(stop is not None and before(end_, stop), "ComfyUI evicted MinerU mid-parse")
    check(before(stop, sim.at("a4.comfyui", "started")), "ComfyUI started next to MinerU")


@with_gq
def case_mineru_never_next_to_a_lease(sim, gq):
    """MinerU needs ~10.4 GiB: it never loads on a card where a gq lease holds memory, however little.
    With both A2000s leased the parse gets 503 + Retry-After, and loads once a card is free."""
    gq.set(direct=[{**A2_JOB, "gb": 1.2}, {**A2_JOB, "gpu": 4, "uuid": "GPU-a4", "gb": 1.2}])
    conn = httpclient.HTTPConnection("127.0.0.1", MINERU_PORT, timeout=60, source_address=("127.0.0.2", 0))
    conn.request("POST", "/file_parse", body=b"x")
    r = conn.getresponse()
    r.read()
    check(r.status == 503 and r.getheader("Retry-After"), f"got {r.status}, expected 503 + Retry-After")
    check(not [e for e in sim.events() if e["event"] == "started"], "MinerU loaded next to a lease")
    gq.set(direct=[{**A2_JOB, "gb": 1.2}])
    st, _, where = mineru("POST", "/file_parse", b"x", placed=True)
    check(st == 200 and where == "a4.mineru", f"got {st} on {where} once a4 was free")


@with_gq
def case_gq_off(sim, gq):
    """booking.enabled: false: no call to gq at all. Plain names still work (loaded or free card),
    leases are not known, a pass is no key on :9292, and MinerU clients that send one still parse."""
    gq.set(direct=[A2_JOB], bookings=[booking("1", "llm", key="gqp_secret")])
    check(status("llm", KEY) == 200, "a plain name failed")
    check(status("llm", "gqp_secret") == 401, "a pass worked as a key with gq off")
    st, _, where = mineru("POST", "/file_parse", b"x", {"Authorization": "Bearer gqp_whatever"}, placed=True)
    check(st == 200 and where == "a2.mineru", f"MinerU with a pass got {st} on {where}")
    check(gq.hits == 0, f"llama-swap called gq {gq.hits} times")


def case_gq_down_falls_back(sim):
    """booking.enabled: true but nothing answers at gq's URL: requests are not held up, MinerU clients
    with a pass still parse (the edge's key admits them), an unknown pass on :9292 gets 503."""
    start = time.time()
    st, body = mineru("POST", "/file_parse", b"x", {"Authorization": "Bearer gqp_whatever"})
    check(st == 200, f"MinerU with a pass got {st}: {body[:120]!r}")
    check(status("llm", KEY) == 200, "a plain name failed")
    check(time.time() - start < 10, f"took {time.time() - start:.1f} s")
    st, _ = http("POST", "/v1/chat/completions", {"model": "llm", "messages": []},
                 {"Authorization": "Bearer gqp_unknown"})
    check(st == 503, f"an unknown pass got {st}, expected 503")


def case_place_without_gq(sim):
    """gq is not running: free cards are used, nothing is evicted, card ids work as before."""
    sim.llm("llm", "a", 0).join()
    sim.llm("other", "b", 0).join()
    check([sim.results[t][2] for t in "ab"] == [200, 200], "a free card was not used")
    sim.llm("c2.llm", "c", 0).join()
    check(sim.at("c2.other", "stopped"), "a c2. request did not swap as before")
    check(status("other") == 503, "a plain name evicted a model without knowing the bookings")


def case_production_config_loads(sim):
    """The real config.yaml is accepted by the patched llama-swap, and lists the plain names. The
    simulation has its own config, so it would not notice an error in the generated one."""
    port = LS_PORT + 100
    with open(os.path.join(SIM, "llama-swap-prod.log"), "w") as log:
        proc = subprocess.Popen(
            [sim.binary, "--config", os.path.join(REPO, "config.yaml"), "--listen", f"127.0.0.1:{port}"],
            env=dict(os.environ, LLAMASWAP_API_KEY=KEY, GQ_BOOKINGS_URL="http://127.0.0.1:1/bookings"),
            start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            check(proc.poll() is None, "llama-swap refused config.yaml (see llama-swap-prod.log)")
            try:
                conn = httpclient.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", "/v1/models", headers={"Authorization": f"Bearer {KEY}"})
                ids = {m["id"] for m in json.loads(conn.getresponse().read())["data"]}
                break
            except OSError:
                time.sleep(0.1)
        check({"qwen3.8-27b", "c0.qwen3.8-27b", "c2.qwen3.8-27b"} <= ids, "names are missing")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(20)


CASES = [case_render_outlives_ttl, case_no_gap_at_submit, case_gateway_sequence,
         case_results_kept_until_ack, case_ack_timeout, case_wholebox_waits, case_watchdog,
         case_llamaswap_unreachable, case_prompt_during_pending_swap,
         case_edge_without_llamaswap_keys, case_edge_drain, case_gate_waits_for_work, case_gate_abort,
         case_gate_startup_clears_flag, case_gate_deploy_no_effect,
         case_gate_no_webhook_no_drain,
         case_api_key_lan, case_api_key_browser_ui, case_api_key_hold_still_opens,
         case_browser_basic_auth,
         case_mineru_health_does_not_load, case_mineru_sync_outlives_ttl,
         case_mineru_wholebox_coexists, case_mineru_async_polling, case_mineru_port_is_narrow, case_mineru_port_keeps_a_pass,
         case_mineru_drain, case_mineru_avoids_a_leased_card, case_mineru_one_copy_at_a_time,
         case_mineru_on_a4_finishes_before_comfyui, case_mineru_never_next_to_a_lease,
         case_gq_off, case_gq_down_falls_back, case_place_uses_the_free_card, case_place_never_evicts_a_booked_model,
         case_place_avoids_direct_jobs, case_release_unloads_after_the_last_request,
         case_pass_works_as_api_key, case_place_without_gq, case_production_config_loads]

# Cases that need llama-swap started with apiKeys configured.
KEY_CASES = {"case_api_key_lan", "case_api_key_browser_ui", "case_api_key_hold_still_opens",
             "case_browser_basic_auth", "case_mineru_health_does_not_load",
             "case_mineru_async_polling",
             "case_mineru_port_is_narrow", "case_mineru_drain", "case_pass_works_as_api_key",
             "case_gq_off", "case_gq_down_falls_back"}
# Cases that run with booking.enabled: false.
GQ_OFF_CASES = {"case_gq_off"}


def main():
    binary, caddy = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    wanted = set(sys.argv[3:])
    failed = 0
    for case in CASES:
        if wanted and case.__name__ not in wanted:
            continue
        sim = Sim(binary, caddy)
        try:
            sim.start(api_key=KEY if case.__name__ in KEY_CASES else "",
                      gq=case.__name__ not in GQ_OFF_CASES)
            case(sim)
            print(f"PASS {case.__name__}")
        except Exception as exc:  # AssertionError or plumbing failure
            failed += 1
            print(f"FAIL {case.__name__}: {exc}")
            sim.dump()
        finally:
            sim.stop()
    print(f"\n{'all passed' if not failed else f'{failed} failed'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
