"""Graphical launcher for Kilix model benchmarks."""
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from .yesno.cli import default_state
from .yesno.suites import SUITES
from .yesno.worker import HOSTED, PROVIDERS, stop_run
from .summarize import __main__ as summarize

SUMMARIZE = "Summarization"

GROUPS = {
    "Yes/No": {suite.label: suite.key for suite in SUITES.values()},
    "Free Text": {"Kilix Operations": "kilix_ops", "IFEval": "ifeval", "GSM8K": "gsm8k"},
    "Coding": {"CRUXEval": "cruxeval", "HumanEval+": "humaneval-plus",
               "Terminal-Bench 2.0": "terminal-bench"},
    SUMMARIZE: {"Kilix Summarize": "summarize"},
}


class Bench:
    def __init__(self, root):
        self.root = root
        root.title("Kilix Bench")
        frame = ttk.Frame(root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(8, weight=1)
        self.group = self.field(frame, 0, "Category", list(GROUPS))
        self.suite = self.field(frame, 1, "Suite", list(GROUPS["Yes/No"]))
        self.provider = self.field(frame, 2, "Provider", PROVIDERS)
        self.model = self.field(frame, 3, "Model")
        self.browse = ttk.Button(frame, text="Choose GGUF…", command=self.choose)
        self.browse.grid(row=3, column=2)
        self.effort = self.field(frame, 4, "Reasoning effort")
        self.endpoint = self.field(frame, 5, "Endpoint")
        self.endpoint.insert(0, os.getenv("PUZZLLM_FREE_TEXT_ENDPOINT", ""))
        self.actions = ttk.Frame(frame)
        self.actions.grid(row=7, columnspan=3, sticky="w", pady=8)
        self.buttons = {}
        for action in ("Run", "Stop", "Status", "Rankings", "Answers", "Reports"):
            button = ttk.Button(self.actions, text=action, command=lambda a=action: self.launch(a))
            button.pack(side="left")
            self.buttons[action] = button
        self.output = ScrolledText(frame, width=85, height=20, wrap="word", state="disabled")
        self.output.grid(row=8, columnspan=3, sticky="nsew")
        self.group.bind("<<ComboboxSelected>>", self.change_group)
        self.provider.bind("<<ComboboxSelected>>", self.refresh)
        self.proc = None
        self.running_suite = None
        self.events = Queue()
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def field(self, frame, row, label, values=None):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
        if values:
            entry = ttk.Combobox(frame, values=values, state="readonly")
            entry.current(0)
        else:
            entry = ttk.Entry(frame)
        entry.grid(row=row, column=1, sticky="ew", pady=3)
        return entry

    def choose(self):
        path = filedialog.askopenfilename(filetypes=[("GGUF models", "*.gguf"), ("All files", "*")])
        if path:
            self.model.delete(0, "end")
            self.model.insert(0, path)

    def change_group(self, event):
        self.suite.configure(values=list(GROUPS[self.group.get()]))
        self.suite.current(0)
        self.provider.configure(values=summarize.PROVIDERS if self.group.get() == SUMMARIZE else PROVIDERS)
        self.provider.current(0)
        self.refresh()

    def refresh(self, event=None):
        yesno = self.group.get() == "Yes/No"
        summary = self.group.get() == SUMMARIZE
        idle = self.proc is None
        for widget in (self.group, self.suite):
            widget.configure(state="readonly" if idle else "disabled")
        provider = self.provider.get()
        self.provider.configure(state="readonly" if idle and (yesno or summary) else "disabled")
        self.endpoint.configure(state="normal" if idle and not yesno and (not summary or provider == "endpoint")
                                else "disabled")
        self.effort.configure(state="normal" if idle and (yesno or summary) and
                              (provider in HOSTED or provider == "kilix-harness") else "disabled")
        self.model.configure(state="normal" if idle else "disabled")
        self.browse.configure(state="normal" if idle else "disabled")
        for action, button in self.buttons.items():
            enabled = (self.running_suite is not None if action == "Stop" else
                       idle and (yesno or action in ("Run", "Reports") or (summary and action == "Rankings")))
            button.configure(state="normal" if enabled else "disabled")

    def write(self, line, clear=False):
        self.output.configure(state="normal")
        if clear:
            self.output.delete("1.0", "end")
        self.output.insert("end", line)
        self.output.see("end")
        self.output.configure(state="disabled")

    def launch(self, action):
        suite = GROUPS[self.group.get()][self.suite.get()]
        state = default_state()
        if suite in SUITES:
            folder = SUITES[suite].folder(state)
        elif suite == "summarize":
            folder = summarize.results_dir(state)
        else:
            folder = state / "bench" / ("coding" if self.group.get() == "Coding" else "free-text") / suite
        if action == "Reports":
            if folder.is_dir():
                try:
                    subprocess.Popen(["xdg-open", str(folder)])
                except OSError as exc:
                    self.write(str(exc) + "\n")
            else:
                self.write("No reports saved yet.\n")
            return
        if action == "Stop":
            if suite in SUITES:
                self.write("Stop requested.\n" if stop_run(folder) else "Worker is starting or already finished.\n")
            elif self.proc and self.proc.poll() is None:
                self.proc.terminate()
            return
        env = os.environ.copy()
        model = self.model.get().strip()
        if suite in SUITES:
            cmd = ["kilix_bench", "yesno", "--suite", suite, action.lower()]
            if action == "Run":
                cmd.extend([self.provider.get(), model])
                if self.provider.get() in HOSTED and self.effort.get().strip():
                    cmd.extend(["--effort", self.effort.get().strip()])
        elif suite == "summarize":
            cmd = ["kilix_bench.summarize", "--state", str(state)]
            if action == "Rankings":
                cmd.append("rankings")
            else:
                provider = self.provider.get()
                cmd.extend(["run", "--provider", provider, "--model", model])
                if self.effort.get().strip() and (provider in HOSTED or provider == "kilix-harness"):
                    cmd.extend(["--effort", self.effort.get().strip()])
                if provider == "endpoint":
                    cmd.extend(["--endpoint", self.endpoint.get().strip()])
        else:
            endpoint = self.endpoint.get().strip()
            env["PUZZLLM_FREE_TEXT_ENDPOINT"] = endpoint
            if endpoint and model:
                env["PUZZLLM_FREE_TEXT_MODEL"] = model
            cmd = ["kilix_bench.model_run", suite, str(state), model]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
        try:
            self.proc = subprocess.Popen([sys.executable, "-u", "-m", *cmd], env=env,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, errors="replace")
        except OSError as exc:
            self.write(str(exc) + "\n")
            return
        self.running_suite = suite if action == "Run" else None
        self.refresh()
        self.write(f"{self.suite.get()} — {action}\n", clear=True)
        Thread(target=self.read_output, args=(self.proc,), daemon=True).start()
        self.root.after(50, self.poll)

    def read_output(self, proc):
        with proc.stdout:
            for line in proc.stdout:
                self.events.put(line)
        self.events.put(proc.wait())

    def poll(self):
        for _ in range(100):
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            if isinstance(event, int):
                self.write(f"Exited with status {event}.\n" if event else "Finished.\n")
                self.proc = self.running_suite = None
                self.refresh()
                return
            self.write(event)
        self.root.after(50, self.poll)

    def close(self):
        if self.proc and self.proc.poll() is None:
            # Yes/no journals have independent workers and can be rejoined.
            self.proc.terminate()
        self.root.destroy()


def main():
    root = tk.Tk()
    Bench(root)
    root.mainloop()
