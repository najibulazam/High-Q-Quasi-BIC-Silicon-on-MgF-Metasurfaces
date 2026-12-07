# benchmark/pipeline.py
"""Engine behind run1 ... run5. Not started directly.

Each run file runs a fixed list of stages in order:
    s0 preflight (always) -> smoke test (optional) -> its stages -> push after every stage
Every stage output goes to the console and to benchmark/logs/<run name>_<time>/. Any error stops the run at once,
and nothing is pushed after an error. A finished stage writes benchmark/results/state/<stage>.json, and a run only
starts when the stages of the runs before it are finished.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
if sys.platform == "win32":
    os.system("")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CLR_RESET, CLR_BOLD = "\033[0m", "\033[1m"
CLR_CYAN, CLR_GREEN, CLR_YELLOW, CLR_RED, CLR_GRAY, CLR_BLUE = "\033[1;36m", "\033[1;32m", "\033[1;33m", "\033[1;31m", "\033[90m", "\033[1;34m"
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

STAGES = {
    "s0": ("s0_preflight", "preflight"),
    "s1": ("s1_prepare_data", "data snapshot and split"),
    "s2": ("s2_classical", "classical ML baselines"),
    "s3": ("s3_train_forward", "forward-model training"),
    "s4": ("s4_train_inverse", "inverse-model training"),
    "s5": ("s5_evaluate", "test-set evaluation"),
    "s6": ("s6_data_efficiency", "data-efficiency study"),
    "s7": ("s7_report", "report"),
    "s8": ("s8_fdtd_verify", "FDTD verification"),
}
SMOKE_ORDER = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]   # s8 needs Lumerical and is checked by its own sanity test
PUSH_PATHS = ["benchmark/results", "benchmark/logs"]
STATE_DIR = os.path.join(HERE, "results", "state")


def usage_and_flags(doc):
    a = sys.argv[1:]
    if "-h" in a or "--help" in a:
        print(doc)
        sys.exit(0)
    bad = [x for x in a if x not in ("--no-smoke", "--no-push")]
    if bad:
        print(f"unknown option(s): {bad}. Valid: --no-smoke --no-push")
        sys.exit(2)
    return "--no-smoke" in a, "--no-push" in a


class Pipeline:
    def __init__(self, run_name, stages, requires=(), need_lumerical=False, no_smoke=False, no_push=False):
        self.run_name, self.stages, self.requires = run_name, list(stages), list(requires)
        self.need_lumerical, self.no_smoke, self.no_push = need_lumerical, no_smoke, no_push
        self.run_id = f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.log_dir = os.path.join(HERE, "logs", self.run_id)
        os.makedirs(self.log_dir, exist_ok=True)
        self.plog = open(os.path.join(self.log_dir, "pipeline.txt"), "a", encoding="utf-8")
        self.status = {"run": run_name, "run_id": self.run_id, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "stages_planned": self.stages, "stages": []}
        self.t0 = time.time()

    # ---------------------------------------------------------------- output
    def out(self, text):
        print(text, flush=True)
        self.plog.write(ANSI.sub("", text) + "\n")
        self.plog.flush()

    def head(self, text, colour=CLR_CYAN):
        self.out(f"{colour}{'#' * 72}{CLR_RESET}")
        self.out(f"{colour}#{CLR_RESET} {CLR_BOLD}{text}{CLR_RESET}")
        self.out(f"{colour}{'#' * 72}{CLR_RESET}")

    def save_status(self, state):
        self.status["state"] = state
        self.status["elapsed_seconds"] = round(time.time() - self.t0)
        for p in (os.path.join(self.log_dir, "status.json"), os.path.join(HERE, "logs", "latest_status.json")):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.status, f, indent=2)

    # ---------------------------------------------------------------- stage runner
    def run_stage(self, key, mode="full"):
        script = STAGES[key][0]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", BENCH_MODE=mode)
        if self.no_push:
            env["BENCH_NO_PUSH"] = "1"
        if self.need_lumerical and key == "s0":
            env["BENCH_NEED_LUMERICAL"] = "1"
        cmd = [sys.executable, "-u", os.path.join(HERE, script + ".py")]
        log_path = os.path.join(self.log_dir, ("smoke_" if mode == "smoke" else "") + script + ".txt")
        t = time.time()
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} | mode {mode} | {' '.join(cmd)}\n")
            log.flush()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                 env=env, cwd=ROOT)
            try:
                for line in p.stdout:
                    print(line, end="", flush=True)
                    log.write(ANSI.sub("", line))
                    log.flush()
                code = p.wait()
            except KeyboardInterrupt:
                p.terminate()
                p.wait()
                log.write("===== interrupted by the user (Ctrl+C)\n")
                raise
            log.write(f"===== exit code {code} after {time.time() - t:.0f}s\n")
        return code, time.time() - t, log_path

    # ---------------------------------------------------------------- git
    def git(self, *args, timeout=300):
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                              timeout=timeout, cwd=ROOT)

    def push(self, message):
        """Commits results and logs, then pushes. A failed push never stops the run; it is retried at the next milestone."""
        if self.no_push:
            self.out(f"{CLR_GRAY}[PUSH]   skipped (--no-push){CLR_RESET}")
            return
        self.save_status(self.status.get("state", "running"))
        try:
            self.git("add", *PUSH_PATHS)
            c = self.git("commit", "-m", message)
            if c.returncode and "nothing to commit" not in (c.stdout + c.stderr):
                self.out(f"{CLR_YELLOW}[PUSH]   commit failed: {(c.stdout + c.stderr).strip()[-300:]}{CLR_RESET}")
                return
            for attempt in range(1, 4):
                p = self.git("push", "origin", "HEAD")
                if p.returncode == 0:
                    self.out(f"{CLR_GREEN}[PUSH]{CLR_RESET}   pushed to GitHub: {message}")
                    return
                err = p.stderr.strip()
                if "rejected" in err or "fetch first" in err or "non-fast-forward" in err:
                    self.out(f"{CLR_YELLOW}[PUSH]   remote has new commits, pulling them first (rebase){CLR_RESET}")
                    r = self.git("pull", "--rebase", "--autostash", "origin", "HEAD")
                    if r.returncode:
                        self.git("rebase", "--abort")
                        self.out(f"{CLR_YELLOW}[PUSH]   pull failed, will try at the next milestone: {r.stderr.strip()[-300:]}{CLR_RESET}")
                        return
                    continue
                self.out(f"{CLR_YELLOW}[PUSH]   attempt {attempt} failed: {err[-300:]}{CLR_RESET}")
                time.sleep(15)
            self.out(f"{CLR_YELLOW}[WARN]   push failed; results are committed locally and will be pushed at the next milestone{CLR_RESET}")
        except Exception as e:
            self.out(f"{CLR_YELLOW}[WARN]   push error: {e}{CLR_RESET}")

    # ---------------------------------------------------------------- flow
    def stop(self, label, code, log_path):
        rel = os.path.relpath(log_path, ROOT) if log_path else "-"
        self.status["stages"].append({"stage": label, "result": "FAILED", "exit_code": code, "log": rel})
        self.save_status(f"FAILED at {label}")
        self.out("")
        self.head(f"{self.run_name.upper()} STOPPED: {label} failed (exit code {code})", CLR_RED)
        self.out(f"{CLR_RED}[ERROR]{CLR_RESET}  full log : {rel}")
        self.out(f"{CLR_RED}[ERROR]{CLR_RESET}  run logs : {os.path.relpath(self.log_dir, ROOT)}")
        self.out(f"{CLR_YELLOW}[NEXT]{CLR_RESET}   1. read the log above")
        self.out(f"{CLR_YELLOW}[NEXT]{CLR_RESET}   2. send it:   python benchmark/push_logs.py")
        self.out(f"{CLR_YELLOW}[NEXT]{CLR_RESET}   3. after the fix: git pull, then run python benchmark/{os.path.basename(sys.argv[0])} again")
        self.out(f"{CLR_GRAY}         finished stages and models are kept and skipped{CLR_RESET}")
        sys.exit(code or 1)

    def check_requirements(self):
        missing = [k for k in self.requires if not os.path.exists(os.path.join(STATE_DIR, f"{k}.json"))]
        if missing:
            self.out(f"{CLR_RED}[ERROR]{CLR_RESET}  {self.run_name} needs finished stage(s) {', '.join(missing)} "
                     f"({', '.join(STAGES[k][1] for k in missing)}). Run the earlier run file first.")
            self.save_status("FAILED: earlier run not finished")
            sys.exit(1)

    def smoke(self):
        """Runs the stages up to the last stage of this run on 600 samples with tiny epochs, in benchmark/_smoke (never pushed)."""
        last = max((SMOKE_ORDER.index(k) for k in self.stages if k in SMOKE_ORDER), default=-1)
        if last < 0:
            return
        keys = SMOKE_ORDER[: last + 1]
        shutil.rmtree(os.path.join(HERE, "_smoke"), ignore_errors=True)
        self.head(f"SMOKE TEST: {', '.join(keys)} on 600 samples with tiny epochs (a few minutes)", CLR_BLUE)
        t = time.time()
        for key in keys:
            self.out(f"{CLR_BLUE}[SMOKE]{CLR_RESET}  {key} {STAGES[key][1]}")
            code, _, log_path = self.run_stage(key, mode="smoke")
            if code:
                self.stop(f"smoke test of {key} {STAGES[key][1]}", code, log_path)
        self.status["stages"].append({"stage": "smoke", "result": "OK", "seconds": round(time.time() - t)})
        self.out(f"{CLR_GREEN}[OK]{CLR_RESET}     smoke test passed in {time.time() - t:.0f}s, starting the real stages")

    def mark_done(self, key, sec):
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(os.path.join(STATE_DIR, f"{key}.json"), "w", encoding="utf-8") as f:
            json.dump({"stage": key, "title": STAGES[key][1], "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "seconds": round(sec), "run_id": self.run_id}, f, indent=2)

    def run(self):
        try:
            self._run()
        except KeyboardInterrupt:
            self.save_status("INTERRUPTED (Ctrl+C)")
            print(f"\n{CLR_YELLOW}[STOP]{CLR_RESET}   interrupted by the user. Run the same file again to resume.")
            sys.exit(130)

    def _run(self):
        self.head(f"{self.run_name.upper()}  |  {self.run_id}  |  stages {', '.join(self.stages)}")
        self.out(f"{CLR_GRAY}logs: {os.path.relpath(self.log_dir, ROOT)}{CLR_RESET}")
        self.save_status("running")
        self.check_requirements()
        for key in ["s0"] + self.stages:
            title = STAGES[key][1]
            self.out("")
            self.head(f"STAGE {key}: {title}")
            code, sec, log_path = self.run_stage(key)
            if code:
                self.stop(f"{key} {title}", code, log_path)
            self.status["stages"].append({"stage": key, "title": title, "result": "OK", "seconds": round(sec)})
            m, s = divmod(int(sec), 60)
            self.out(f"{CLR_GREEN}[OK]{CLR_RESET}     {key} {title} finished in {m}m {s:02d}s "
                     f"(run total {(time.time() - self.t0) / 3600:.2f} h)")
            if key == "s0":
                if not self.no_smoke:
                    self.smoke()
                continue
            self.mark_done(key, sec)
            self.save_status("running")
            self.push(f"benchmark {self.run_name} {key}: {title} done ({self.run_id})")
        self.save_status("FINISHED")
        self.push(f"benchmark {self.run_name} finished ({self.run_id})")
        self.out("")
        self.head(f"{self.run_name.upper()} FINISHED in {(time.time() - self.t0) / 3600:.2f} h", CLR_GREEN)
