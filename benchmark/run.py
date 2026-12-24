#!/usr/bin/env python3
"""Measure how much CUDA code CudaPort really handles.

  benchmark/run.py random --count 100     Random programs that compare every GPU answer with the CPU's.
  benchmark/run.py real                   The CUDA programs of HeCBench, which this downloads (650 MB on disk).
  benchmark/run.py real --part 2/4        Every fourth of them, to share the work between Macs.
  benchmark/run.py real nn bitonic-sort   Only these.
  benchmark/run.py report *.json          Put the results of several runs together.

Everything runs at low priority and is stopped above --memory, GPU memory included.
"""
import argparse
import collections
import concurrent.futures
import ctypes
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
TOOL = HERE.parent / "cudaport"
RUNTIME = HERE.parent / "runtime"
HECBENCH = "https://github.com/ORNL/HeCBench.git", "c3e01fcd988975721c05cf00d7e852682b243166"

# The programs are other people's: they get no network, and cannot change or read anything personal.
SANDBOX = """(version 1) (allow default) (deny network*) (deny file-write*)
(allow file-write* (subpath (param "OUT")) (subpath (param "PROGRAMS")) (subpath "/private/var/folders") (subpath "/dev"))
(deny file-read* (subpath (string-append (param "HOME") "/.ssh")) (subpath (string-append (param "HOME") "/.config"))
 (subpath (string-append (param "HOME") "/Library/Keychains")) (subpath (string-append (param "HOME") "/Documents"))
 (subpath (string-append (param "HOME") "/Desktop")))"""

# Every build compiles the same runtime, so keep it.
COMPILER = """#!/bin/bash
case " $* " in *"/runtime/runtime.mm "*)
  [ -s "$CUDAPORT_KEPT" ] || { xcrun clang++ "$@" && cp "${@: -1}" "$CUDAPORT_KEPT.$$" && mv "$CUDAPORT_KEPT.$$" "$CUDAPORT_KEPT"; exit; }
  exec cp "$CUDAPORT_KEPT" "${@: -1}";;
esac
exec xcrun clang++ "$@"
"""

MEANINGS = {
    "right": "Gave the right answers, by the program's own check",
    "finished": "Finished, but the program does not check itself",
    "WRONG": "Said that something is wrong",
    "crashed": "Crashed or stopped with an error",
    "GPU error": "The GPU reported an error",
    "no GPU": "Could not be tested: the GPU of that Mac had crashed",
    "shared": "Could not be tested: virtual Macs cannot share memory between CPU and GPU",
    "too slow": "Stopped for taking too long",
    "too big": "Stopped for using too much memory",
    "needs a file": "Needs a data file that is not included",
    "builds": "Builds, but was not run",
    "no build": "Does not build yet",
}


def processes(first):
    """A process and everything that it started."""
    listed = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    table, found = [tuple(map(int, line.split())) for line in listed.splitlines()], {first}
    while more := {p for p, parent in table if parent in found} - found:
        found |= more
    return found


def megabytes(first):
    """Memory of a process and its children as Activity Monitor counts it, with the GPU's."""
    library, total = ctypes.CDLL("/usr/lib/libproc.dylib"), 0
    for pid in processes(first):
        usage = (ctypes.c_uint64 * 64)()
        if library.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0:
            total += usage[9] / 1048576
    return total


class Runner:
    def __init__(self, options):
        self.options = options
        self.out = options.out.resolve()
        (self.out / "bin").mkdir(parents=True, exist_ok=True)
        compiler = self.out / "bin" / "clang++"
        compiler.write_text(COMPILER)
        compiler.chmod(0o755)
        self.kept = tempfile.mkdtemp(dir=self.out, prefix="runtime-") + "/runtime.o"

    def run(self, command, folder, seconds):
        """Returns the exit code, "too big" or "too slow", and what was printed."""
        environment = {**os.environ, "PATH": f"{self.out}/bin:{os.environ['PATH']}", "CUDAPORT_KEPT": self.kept}
        for secret in [name for name in environment if re.search("TOKEN|SECRET|PASSWORD|_KEY", name)]:
            del environment[secret]
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen(
                ["nice", "-n", "15", "sandbox-exec", "-D", f"OUT={self.out}", "-D", f"HOME={pathlib.Path.home()}",
                 "-D", f"PROGRAMS={self.options.programs.resolve()}", "-p", SANDBOX, *map(str, command)],
                cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=environment)
            start, stopped = time.time(), None
            while process.poll() is None and not stopped:
                time.sleep(0.1)
                if megabytes(process.pid) > self.options.memory:
                    stopped = "too big"
                elif time.time() - start > seconds or os.fstat(log.fileno()).st_size > 2e7:
                    stopped = "too slow"
            if stopped:
                for pid in processes(process.pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
            process.wait()
            log.seek(0)
            return stopped or process.returncode, log.read(3_000_000).decode(errors="replace")

    def build(self, name, folder, arguments):
        """Returns the program, or None, and why it does not build: in short, and all errors."""
        program = self.out / "programs" / name
        program.parent.mkdir(exist_ok=True)
        code, log = self.run([sys.executable, TOOL, *arguments, "-w", "-ferror-limit=3", "-o", program], folder, 120)
        if code == 0:
            return program, "", ""
        first = next((line for line in log.splitlines() if "error:" in line), log.strip()[-200:] or str(code))
        errors = "\n".join(line for line in log.splitlines() if re.search(r"error|cudaport:|undefined|symbol|referenced from", line, re.I))
        return None, re.sub(r"^.*?error: ", "", first)[:160], errors[:1500]


def judge(code, log):
    """One of the MEANINGS for a program that ran."""
    if "cudaport: no Metal device" in log:
        return "no GPU"
    if "so memory that both share is not available" in log:
        return "shared"
    if re.search(r"^cudaport: .*(error|fail)", log, re.I | re.M):
        return "GPU error"
    if code in ("too big", "too slow"):
        return code
    if re.search(r"^\W*pass(ed)?\W*$", log, re.I | re.M) and code == 0:
        return "right"
    if re.search(r"(cannot|can't|could ?n[o']t|fail(ed)? to|not able to|unable to|error).{0,25}(open|load|read|stat|find|import)|(not|n't) (be |been )?(opened|found|exist)|no such file|file error|filesystem::exists|Assertion failed: \((file|f != NULL)\)|bad file|invalid infile|file open fails|the \w+ input file|<input_file_name>|^usage: .*(-grid|infile)", log, re.I | re.M):
        return "needs a file"
    if re.search(r"\bfail(ed|ure)?\b|\bmismatch|\bincorrect\b|\bwrong\b|\bERROR:(?! *[-.\d])|\bnan\b", log, re.I):
        return "WRONG"
    if code != 0:
        return "crashed"
    return "right" if re.search(r"\bpass(ed)?\b|\bsuccess|\bcorrect\b", log, re.I) else "finished"


# HeCBench ----------------------------------------------------------------------------------------

def download(folder):
    if (folder / "src").is_dir():
        return
    address, version = HECBENCH
    folder.mkdir(parents=True, exist_ok=True)
    for command in (["init", "-q"], ["fetch", "-q", "--depth", "1", address, version], ["checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", *command], cwd=folder, check=True)


def describe(folder):
    """What a program's Makefile would build and run."""
    found = {"sources": [], "-I": [], "-D": [], "run": ["./main"]}
    for target in ([], ["run"]):
        # -n only prints the commands, and -B pretends that nothing is built yet.
        printed = subprocess.run(["make", "-n", "-B", "CC=NVCC", "NVCC=NVCC", *target], cwd=folder,
                                 capture_output=True, text=True, timeout=30).stdout.replace("\\\n", " ")
        for line in printed.splitlines():
            if target:
                if re.match(r"\s*(time )?\./", line):
                    found["run"] = shlex.split(re.split(r"[|;>]", line.replace("time ", "", 1))[0])
                    break
                continue
            try:
                words = shlex.split(line)
            except ValueError:
                continue
            if not words or not re.search(r"NVCC|g\+\+|gcc|cc$|clang", words[0]):
                continue
            words = iter(words[1:])
            for word in words:
                if word in ("-o", "-Xcompiler", "-x"):
                    next(words, None)
                elif word[:2] in ("-I", "-D"):
                    found[word[:2]].append(word[2:] or next(words, ""))
                elif re.search(r"\.(cu|cpp|cc|c|cxx)$", word):
                    found["sources"].append(word)
    return {key: value if key == "run" else list(dict.fromkeys(value)) for key, value in found.items()}


def real(runner, options):
    download(options.programs)
    folders = sorted(f for f in (options.programs / "src").glob("*-cuda") if f.is_dir())
    part, parts = map(int, options.part.split("/"))
    folders = [f for f in folders[part - 1::parts] if not options.names or f.name[:-5] in options.names]

    def build(folder):
        try:
            about = describe(folder)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            return folder, None, None, f"cannot read its Makefile: {type(error).__name__}", ""
        if not about["sources"]:
            return folder, None, None, "cannot read its Makefile", ""
        arguments = [*about["sources"], *(f"{kind}{value}" for kind in ("-I", "-D") for value in about[kind])]
        return folder, about, *runner.build(folder.name, folder, [a for a in arguments if a not in ("-I", "-D")])

    def attempt(folder, about, program, why, errors):
        if not program:
            return {"result": "no build", "why": why, "output": errors}
        if not options.seconds:
            return {"result": "builds"}
        code, log = runner.run([program, *about["run"][1:]], folder, options.seconds)
        return {"result": judge(code, log), "code": code, "output": log[:1500] + log[1500:][-1500:]}

    check = runner.build("check", options.programs, [TOOL.parent / "examples" / "vector_add.cu"])[0] if options.seconds else None

    def gpu_works():  # A program that hangs the GPU takes it away from the ones after it too, for a minute or for good.
        for wait in (0, 15, 30, 60, 60):
            time.sleep(wait)
            if runner.run([check], options.programs, 30)[0] == 0:
                return True
        return False

    gone = False
    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        for built in pool.map(build, folders):
            result = {"result": "no GPU", "code": None, "output": ""} if gone and built[2] else attempt(*built)
            missing = result["result"] == "no GPU" or result.get("output", "").strip() == "error: the GPU side did not compile"
            if check and not gone and (missing or result["result"] in ("GPU error", "too slow", "too big")):
                gone = not gpu_works()
                if missing and not gone:
                    built = built if built[2] else build(built[0])
                    result = attempt(*built)
            if built[2]:
                built[2].unlink()
            yield built[0].name[:-5], result


# Random programs ---------------------------------------------------------------------------------

def random_programs(runner, options):
    import generate
    folder = runner.out / "random"
    folder.mkdir(exist_ok=True)

    def build(seed):
        source = folder / f"{seed}.cu"
        source.write_text(generate.program(seed))
        return seed, source, *runner.build(f"random-{seed}", folder, [source])

    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        for seed, source, program, why, errors in pool.map(build, range(options.seed, options.seed + options.count)):
            if not program:
                yield f"random {seed}", {"result": "no build", "why": why, "output": errors}
                continue
            code, log = runner.run([program], folder, options.seconds)
            right = code == 0 and re.search(r"^random: .* 0 wrong", log, re.M)
            result = "right" if right else "WRONG" if re.search(r"^random: ", log, re.M) else judge(code, log)
            yield f"random {seed}", {"result": result, "code": code, "output": log[:3000]}
            program.unlink()
            if right:
                source.unlink()  # The others stay, to find out why.


# Results -----------------------------------------------------------------------------------------

def report(results):
    counts = collections.Counter(r["result"] for r in results.values())
    lines = [f"## {len(results)} programs", "", "| Result | Programs |", "| --- | --- |"]
    lines += [f"| {meaning} | {counts[key]} |" for key, meaning in MEANINGS.items() if counts[key]]
    for key in ("WRONG", "GPU error", "crashed"):
        names = [name for name, r in results.items() if r["result"] == key]
        if names:
            lines += ["", f"**{MEANINGS[key]}:** {', '.join(names)}"]
    reasons = collections.Counter(re.sub(r"'[^']*'", "'..'", r["why"]) if "file not found" not in r["why"] else r["why"]
                                  for r in results.values() if "why" in r)
    if reasons:
        lines += ["", "Most common reasons for not building:", ""]
        lines += [f"- {count} x `{why}`" for why, count in reasons.most_common(25)]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["random", "real", "report"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--count", type=int, default=20, help="random programs to make")
    parser.add_argument("--seed", type=int, default=1, help="number of the first random program")
    parser.add_argument("--part", default="1/1")
    parser.add_argument("--memory", type=int, default=1000, help="megabytes for each program and compiler")
    parser.add_argument("--seconds", type=int, default=15, help="for each program; with 0 they are only built")
    parser.add_argument("--jobs", type=int, default=1, help="programs to build at the same time")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "results")
    parser.add_argument("--programs", type=pathlib.Path, default=HERE / "hecbench", help="where HeCBench is, or will be")
    options = parser.parse_args()

    results = {}
    if options.what == "report":
        for name in options.names:
            results.update(json.loads(pathlib.Path(name).read_text()))
    else:
        runner = Runner(options)
        file = runner.out / f"{options.what}-{options.part.replace('/', '-of-')}.json"
        for name, result in (real if options.what == "real" else random_programs)(runner, options):
            results[name] = result
            print(f"{result['result']:12} {name:28} {result.get('why', '')[:100]}", flush=True)
            file.write_text(json.dumps(results, indent=1))
    text = report(dict(sorted(results.items())))
    print("\n" + text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text)
    if options.what == "random" and any(r["result"] != "right" for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
