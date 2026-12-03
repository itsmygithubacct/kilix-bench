#!/usr/bin/env python3
"""Kilix Ask bench: walk a person through the aspect list and seal each request.

Each request is written in the person's own words and sealed at once as a CMS envelope
(AES-256-GCM) addressed to the evaluator's certificate, so whoever guides the session never
sees the wording. The evaluator alone decrypts, labels and scores.

    bench_ask.py --root DIR [--aspects FILE] [--start N]

DIR holds the evaluator's `recipient.pem` and `recipient.sha256` (SHA-256 of the certificate
in DER form, checked before anything is read) and an `inbox/` folder for the envelopes.
"""
import argparse, datetime as dt, hashlib, json, os, readline, subprocess, sys, tempfile, uuid  # noqa: F401
from pathlib import Path

UTC = dt.timezone.utc
HERE = Path(__file__).resolve().parent
SOURCE = "kilix-bench-ask"


def openssl(args, data):
    return subprocess.run(["openssl", *args], input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, check=True).stdout


def verified_pem(root):
    pem = (root / "recipient.pem").read_bytes()
    der = openssl(["x509", "-outform", "DER"], pem)
    if hashlib.sha256(der).hexdigest() != (root / "recipient.sha256").read_text().strip().lower():
        raise SystemExit("Evaluator certificate fingerprint mismatch; nothing sealed.")
    openssl(["x509", "-checkend", "0", "-noout"], pem)
    return pem


def seal(root, pem, case, text):
    record = {"received_utc": dt.datetime.now(UTC).isoformat(), "source": SOURCE,
              "bench_case": case, "request": text}
    with tempfile.NamedTemporaryFile(dir=root) as cert:
        cert.write(pem)
        cert.flush()
        envelope = openssl(["cms", "-encrypt", "-aes-256-gcm", "-binary", "-outform", "DER", cert.name],
                           json.dumps(record, ensure_ascii=False).encode())
    with tempfile.NamedTemporaryFile(dir=root / "inbox", prefix=".pending-", delete=False) as out:
        pending = Path(out.name)
        try:
            out.write(envelope)
            out.flush()
            os.fsync(out.fileno())
            pending.rename(root / "inbox" / (uuid.uuid4().hex + ".cms"))
        finally:
            pending.unlink(missing_ok=True)


def load_aspects(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            number, kind, aspect = line.split("\t")
            rows.append((int(number), kind, aspect))
    return rows


def clear():
    print("\033[2J\033[3J\033[H", end="", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--aspects", default=HERE / "aspects.tsv", type=Path)
    ap.add_argument("--start", default=1, type=int)
    args = ap.parse_args(argv)
    os.umask(0o077)
    pem = verified_pem(args.root)
    rows = load_aspects(args.aspects)
    i, note, sealed = max(0, args.start - 1), "", 0
    while i < len(rows):
        number, kind, aspect = rows[i]
        clear()
        print(f"Kilix Ask bench   case {number} of {len(rows)}   ({kind})\n\n  {aspect}\n")
        print("Write it the way you would actually ask Kilix, in your own words and language.")
        print("Make up any paths, pane numbers, broker ids and messages. Enter seals it.")
        print("Commands:  /skip  /back  /done\n")
        if note:
            print(note + "\n")
        try:
            text = input("> ").strip()
        except EOFError:
            break
        note = ""
        if not text:
            continue
        if text == "/done":
            break
        if text == "/skip":
            note, i = f"(case {number} skipped)", i + 1
            continue
        if text == "/back":
            note, i = "(went back one; the earlier case stays sealed)", max(0, i - 1)
            continue
        seal(args.root, pem, number, text)
        note, i, sealed = f"Case {number} sealed.", i + 1, sealed + 1
    clear()
    print(f"Bench finished: {sealed} cases sealed in this session.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
