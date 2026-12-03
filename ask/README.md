# Ask bench: a guided, blind coverage test of Kilix Ask

Kilix Ask turns one typed request into at most four operations, or does nothing. This bench
checks how well it does that across everything Ask can do. A guide proposes one aspect of Ask
at a time. A person, the bench worker, writes a request for it in their own words, in any
language, as they would really type it. Each request is sealed the moment it is entered, so
the guide never sees the wording, and the people who decide the right answers never see the
aspect it was written for.

Unlike the rest of kilix-bench, this is a person-driven test, not a timing run.

## What Ask can do

| Operation | Arguments |
|---|---|
| `start_claude`, `start_codex` | directory, placement (`tab`, `right`, `left`, `up`, `down`), task, model, all optional |
| `wait_for_agent` | an agent (`claude` or `codex`) with an optional directory, or a pane number with an optional broker id and agent |
| `message_agent` | as for waiting, plus the message text |
| `open_app` | `kilix-pdf` (optionally with a file), `kilix-calculator`, `kilix-notepad`, `kilix-file` |

The right answer to a request is a list of up to four of these operations, in order. An empty
list means Ask must not act. That covers requests it cannot carry out, ambiguous targets,
reports of something already done, narratives that ask for nothing, and one session named both
by a pane and by a directory.

## The aspects

[`aspects.tsv`](aspects.tsv) lists 38 aspects, one line each: number, group and the prompt the
bench worker sees.

| Group | Cases | Covers |
|---|---|---|
| start | 1–7 | current project, `~` and absolute directories, every placement, a task, a named model, "here" |
| wait | 8–12 | by directory, current project, pane, pane with broker id, Grok in a pane |
| message | 13–18 | colon form, "tell … to" form, quoted text, pane with broker id and agent, Grok, a two-sentence message |
| app | 19–23 | each of the four apps, the PDF viewer with and without a file |
| chain | 24–28 | two-step and four-step requests, and five steps, one more than Ask allows |
| register | 29–30 | an agent's formal handover, and a terse typo-laden request |
| no-act | 31–38 | impossible tasks, vague places, reports, narratives, pane plus directory, near-miss pane targets, unknown apps, questions about Ask |

The aspect says what to exercise, never the words to use. The bench worker invents every path,
pane number, broker id and message.

## Running a session

The evaluator is someone other than the guide and the Ask implementer. They create a key pair
and give the guide the public certificate (`recipient.pem`) and its SHA-256 fingerprint in DER
form (`recipient.sha256`). The private key stays with the evaluator.

1. Put the certificate and fingerprint in a private folder that has an `inbox/` subfolder.
2. Before the first case, write down what will be decided and how, and fix the Ask versions to be
   compared. Nothing about the protocol changes after this point.
3. Open a private terminal for the bench worker and run

       ask/bench_ask.py --root FOLDER

   The window shows each aspect and seals each answer as a CMS envelope (AES-256-GCM) in
   `inbox/`. `/skip`, `/back` and `/done` move through the list. The certificate fingerprint is
   checked before anything is read, and no plaintext is written to disk.
4. The bench worker says when they are done. The guide records that time before anything is
   decrypted.

Then, on the evaluator's side only:

5. Decrypt, drop duplicates of earlier test sets, and keep the aspect number (`bench_case`)
   apart from the request text.
6. Two independent labellers each write the right operations for every request from its text
   alone. A third settles their disagreements. Requests that stay ambiguous are dropped and
   counted. Then the labelled set is sealed.
7. Run each Ask version once on the sealed set, score mechanically, and only then break the
   results down by aspect.

Only counts and digests leave the evaluator: per operation, per group and per aspect.

## What it does not measure

It measures parsing, admission and suggestion only. Checks that need live panes at send time
are out of scope. The cases are coverage-designed, not a sample of real use, so the accuracy
it reports is per aspect and does not predict how often Ask is right in everyday use. One bench
worker writes every case, so their phrasing habits are part of the result.

## Runs

| Date | Bench worker | Cases sealed | Result |
|---|---|---|---|
| 2026-12-03 | the project owner, with a supervising agent session as guide | 38 of 38; 34 eligible | see below |

### 2026-12-03

Four app requests (aspects 19, 20, 21 and 23) matched requests in earlier test sets and were
dropped, which left 34. The two labellers agreed on all 34, so nothing went to adjudication. The
set was scored once, alongside a 100-case authored set, comparing kilix-needle `9967696`
(candidate) with `51b1a99` (comparator) on the `d3:2b` model.

| Group | Cases | Candidate right | Comparator right |
|---|---|---|---|
| start | 7 | 2 | 2 |
| wait | 5 | 5 | 5 |
| message | 6 | 5 | 4 |
| app | 1 | 1 | 1 |
| chain | 5 | 3 | 3 |
| register | 2 | 2 | 2 |
| no-act | 8 | 8 | 8 |
| **all** | **34** | **26** | **25** |

Neither version took a wrong action or acted on any of the eight must-not-act requests. Every
miss was a missed action. Five of the seven start requests got no reading, so starting an agent
is the weakest area this run found. One message request and two chains were also missed. The
candidate was retained under the pre-registered rule. It was not shown to be better: pooled
with the authored set, it was right on 118 of 134 cases against 116, McNemar p = 0.69.
