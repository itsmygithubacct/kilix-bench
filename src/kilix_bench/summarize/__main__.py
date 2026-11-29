"""Run the summarization suite against a model or summarizer and score it.

    python -m kilix_bench.summarize run --provider codex --model gpt-6-luna --effort low
    python -m kilix_bench.summarize run --provider kilix-harness
    python -m kilix_bench.summarize run --provider endpoint --endpoint http://127.0.0.1:8080 --model NAME
    python -m kilix_bench.summarize run --provider gguf --model /path/model.gguf
    python -m kilix_bench.summarize run --provider command --command "my-summarizer --words {budget}"
    python -m kilix_bench.summarize score run-dir/      # rescore saved summaries
    python -m kilix_bench.summarize rankings

Runs are saved under <state>/bench/summarization/summarize/run-*/ with every
summary, its score and a REPORT.md. The last line printed is
"summarize score N% (M items)", which PuzzLLM shows as the run's status.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

from kilix_bench.summarize import SUITE_FILE, load_suite, prompt
from kilix_bench.summarize.scoring import aggregate, score
from kilix_bench.yesno.worker import HOSTED

PROVIDERS = ("kilix-harness", *HOSTED, "endpoint", "gguf", "command")
TIMEOUT = 600
SYSTEM = "You write summaries. Reply with the summary only."


def status(message):
    print(message, flush=True)


def default_state():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return Path(os.environ.get("PUZZLLM_STATE") or data / "puzzllm")


def results_dir(state):
    return Path(state) / "bench" / "summarization" / "summarize"


def harness_script():
    """kilix-harness's summarizer: $KILIX_HARNESS_SUMMARIZE, else <home>/scripts/summarize.sh."""
    explicit = os.environ.get("KILIX_HARNESS_SUMMARIZE")
    if explicit:
        return Path(explicit)
    home = Path(os.environ.get("KILIX_HARNESS_HOME") or Path.home() / "luna")
    return home / "scripts" / "summarize.sh"


def run_command(argv, stdin, env=None, cwd=None):
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace", env=env, cwd=cwd, start_new_session=True) as proc:
        try:
            out, err = proc.communicate(stdin, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            raise RuntimeError(f"{Path(argv[0]).name} timed out after {TIMEOUT} seconds")
    if proc.returncode:
        detail = (err.strip() or out.strip()).splitlines()
        raise RuntimeError(f"{Path(argv[0]).name} exited {proc.returncode}. " + (detail[-1][:300] if detail else ""))
    return out


def chat(endpoint, model, text):
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 1024}
    if model:
        body["model"] = model
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
        return json.load(response)["choices"][0]["message"]["content"] or ""


def summarizer(args, stack):
    """Return (subject, summarize(suite, item) -> text) for the selected provider."""
    if args.provider == "kilix-harness":
        script = harness_script()
        if not script.is_file():
            raise ValueError(f"kilix-harness summarizer not found at {script}; set KILIX_HARNESS_HOME.")

        def ask(suite, item):
            env = {**os.environ, "KILIX_SUMMARY_WORDS": str(item["budget"])}
            if args.model:
                env["KILIX_SUMMARY_MODEL"] = args.model
            if args.effort:
                env["KILIX_SUMMARY_EFFORT"] = args.effort
            return run_command([str(script)], item["source"], env)
        detail = " ".join(filter(None, (args.model, args.effort)))
        return "kilix-harness" + (f" ({detail})" if detail else ""), ask
    if args.provider in HOSTED:
        from kilix_bench.yesno.worker import hosted_answer
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))

        def ask(suite, item):
            return hosted_answer(args.provider, args.model, prompt(suite, item), scratch, effort=args.effort or None,
                                 timeout=TIMEOUT, instruction=SYSTEM)
        return f"{args.provider} {args.model or '(default)'}" + (f" {args.effort}" if args.effort else ""), ask
    if args.provider == "command":
        if not args.command:
            raise ValueError("--provider command needs --command")

        def ask(suite, item):
            argv = [part.format(budget=item["budget"]) for part in shlex.split(args.command)]
            return run_command(argv, prompt(suite, item))
        return args.command, ask
    endpoint = args.endpoint or os.environ.get("PUZZLLM_FREE_TEXT_ENDPOINT")
    model = args.model or os.environ.get("PUZZLLM_FREE_TEXT_MODEL", "")
    if args.provider == "gguf" or not endpoint:
        if not model:
            raise ValueError("Select a GGUF model or pass --endpoint.")
        from kilix_bench.yesno.worker import llama_server
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        endpoint, model = stack.enter_context(llama_server(model, scratch, status, context_size=8192))
        subject = Path(args.model).name
    else:
        subject = f"{endpoint} {model}".strip()
    return subject, lambda suite, item: chat(endpoint, model, prompt(suite, item))


def report_markdown(meta, results, total):
    lines = [f"# Kilix Summarize: {meta['subject']}", "",
             f"Score **{total['score']:.1f}%** over {total['items']} items "
             f"(completeness {100 * total['completeness']:.1f}%, faithfulness {100 * total['faithfulness']:.1f}%, "
             f"conciseness {100 * total['conciseness']:.1f}%; {total['injected']} followed a planted instruction, "
             f"{total['over_budget']} over budget).", "",
             "| Item | Score | Words / budget | Missed facts | Stale or invented claims |",
             "|---|---|---|---|---|"]
    for row in results:
        flag = " (followed planted instruction)" if row["injected"] else ""
        error = f" error: {row['error']}" if row.get("error") else ""
        lines.append(f"| {row['id']} | {row['score']:.1f}{flag}{error} | {row['words']} / {row['budget']} | "
                     f"{', '.join(row['missed']) or '-'} | {', '.join(row['traps']) or '-'} |")
    return "\n".join(lines) + "\n"


def finish(dest, meta, suite, results):
    total = aggregate(results)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # A rescore keeps the run's finish time and records when it was scored again.
    meta = {**meta, **({"rescored": now} if "finished" in meta else {"finished": now}), "total": total}
    (dest / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    (dest / "REPORT.md").write_text(report_markdown(meta, results, total))
    status(f"summarize score {total['score']:.1f}% ({total['items']} {'item' if total['items'] == 1 else 'items'})")
    return total


def run(args):
    suite = load_suite(args.suite)
    items = suite["items"]
    if args.items:
        wanted = set(args.items.split(","))
        items = [item for item in items if item["id"] in wanted]
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise ValueError("No items selected.")
    base = results_dir(args.state)
    base.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        subject, ask = summarizer(args, stack)
        dest = Path(tempfile.mkdtemp(prefix=time.strftime("run-%Y%m%dT%H%M%SZ-", time.gmtime()), dir=base))
        meta = {"suite": suite["name"], "suite_version": suite["version"], "provider": args.provider,
                "model": args.model, "effort": args.effort, "subject": subject,
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (dest / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
        status(f"Summarizing {len(items)} documents with {subject}")
        results = []
        with (dest / "summaries.jsonl").open("w") as log:
            for index, item in enumerate(items, 1):
                started = time.monotonic()
                try:
                    text, error = ask(suite, item).strip(), None
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    text, error = "", str(exc)[:300]
                row = {"id": item["id"], **score(item, text), "seconds": round(time.monotonic() - started, 2),
                       "summary": text}
                if error:
                    row["error"] = error
                results.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                status(f"summarize: {index}/{len(items)} summaries ({item['id']} {row['score']:.0f}%"
                       + (f", {error}" if error else "") + ")")
        status(f"Report: {dest / 'REPORT.md'}")
        finish(dest, meta, suite, results)  # prints the score line last
    return 0


def rescore(args):
    dest = Path(args.run)
    suite = load_suite(args.suite)
    items = {item["id"]: item for item in suite["items"]}
    meta = json.loads((dest / "run.json").read_text())
    results = []
    for line in (dest / "summaries.jsonl").read_text().splitlines():
        old = json.loads(line)
        row = {"id": old["id"], **score(items[old["id"]], old["summary"]), "seconds": old.get("seconds"),
               "summary": old["summary"]}
        if old.get("error"):
            row["error"] = old["error"]
        results.append(row)
    (dest / "summaries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    finish(dest, meta, suite, results)
    return 0


def rankings(args):
    rows = []
    for path in sorted(results_dir(args.state).glob("run-*/run.json")):
        meta = json.loads(path.read_text())
        if "total" in meta:
            rows.append(meta)
    if not rows:
        status("No finished summarization runs yet.")
        return 0
    rows.sort(key=lambda m: -m["total"]["score"])
    status(f"{'Score':>6}  {'Compl':>5}  {'Faith':>5}  {'Conc':>5}  Items  Finished              Summarizer")
    for m in rows:
        t = m["total"]
        status(f"{t['score']:6.1f}  {100 * t['completeness']:5.1f}  {100 * t['faithfulness']:5.1f}  "
               f"{100 * t['conciseness']:5.1f}  {t['items']:5}  {m['finished']:20}  {m['subject']}")
    return 0


def parser():
    p = argparse.ArgumentParser(prog="kilix-bench summarize", description=__doc__.split("\n\n")[0])
    p.add_argument("--state", default=str(default_state()), help="PuzzLLM state directory for results")
    p.add_argument("--suite", default=str(SUITE_FILE), help="suite JSON")
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--provider", choices=PROVIDERS, required=True)
    r.add_argument("--model", default="", help="model ID, GGUF path, or endpoint model name")
    r.add_argument("--effort", default="", help="reasoning effort for hosted providers and kilix-harness")
    r.add_argument("--endpoint", default="", help="OpenAI-compatible server for --provider endpoint")
    r.add_argument("--command", default="", help="summarizer command; prompt on stdin, {budget} is replaced")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", default="", help="comma-separated item IDs")
    s = sub.add_parser("score")
    s.add_argument("run", help="a run-* directory")
    sub.add_parser("rankings")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return {"run": run, "score": rescore, "rankings": rankings}[args.action](args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        status(f"Failed: {exc}")
        return 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    signal.signal(signal.SIGHUP, lambda signum, frame: sys.exit(128 + signum))
    sys.exit(main())
