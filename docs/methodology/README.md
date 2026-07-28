# How Speedwagon-inference was built

Speedwagon-inference is a research system — distributed Mixture-of-Experts inference, a
modified llama.cpp head dispatching routed-expert compute over a wire to remote workers. But
it is also the output of a **method**: almost all of the engineering was done by AI agents,
directed by one human, under a process designed to make that trustworthy. This document is the
honest story of that process. It is written fresh for readers who will never see the internal
ops record, and it is deliberately about the *method*, not the person or the machines.

We call the method **SAHLTT** — after the artifact layers every unit of work passes through:
**S**pec → **A**rch → **H**LD → **T**odos → **T**est. If you are here for the protocol, start
with [the REOP wire spec](../protocol/speedwagon-reo-protocol.md). If you are here because you
are trying to get real engineering out of AI agents, read on — this is what we learned.

---

## The two failure modes it exists to break

Naïve agent coding fails two ways, predictably:

1. **The agent loses context.** Sessions die, context windows saturate, and the thread of
   *why* a decision was made evaporates. The next session re-derives it wrong.
2. **The agent grades its own homework.** The same model that wrote the code reviews the code,
   shares its own blind spots, and declares victory. Confirmation is not verification.

Everything else in the method is a countermeasure to one of these two.

Against context loss: **everything that matters lives on disk.** Project state is files in a
tracked directory, never conversation history. Any agent can be killed and respawned and pick
up exactly where things stood, because the canonical state is always the filesystem — the
specs, the decision log, the per-task packets, the append-only lab notes, the handoff brief.
This is the single design choice that makes the whole apparatus crash-tolerant.

Against self-grading: **review is structurally separated from writing.** The reviewer is always
a different agent from whoever wrote the code — and, as we learned the expensive way, ideally a
*different model family* (see [the review economics](decorrelated-review.md)). Reviewing your
own work is the exact failure the method exists to prevent, so the two roles that never collapse
into one agent are the planner and the reviewer.

---

## The loop

Every unit of work — a "todo," sized down to the smallest competent agent — runs the same loop:

**plan → write → review (loop as needed) → backpass → done.**

- **Plan.** A planner subagent produces the task's execution packet *before any code exists*:
  intent and scope, affected components, the load-bearing decisions with rationale, and a
  concrete test plan naming the tests that must exist and the commands to run them. The packet
  is self-contained — a writer should never have to climb the document tree to start.
  Crucially, packets are expanded **just-in-time**: planning a task in depth before the tasks
  ahead of it are built bakes in assumptions that implementation then invalidates. A coarse
  list runs far ahead; the detailed packet is cut only as a task nears dispatch.
- **Write.** A writer reads the packet (and, if this is a re-run after a rejection, the precise
  gap-fix list first), writes tests, writes code, runs the tests until they genuinely pass, and
  commits — logging its reasoning as it goes. A writer who cannot make tests pass returns an
  escalation. It never fabricates a passing result; an honest "I'm stuck" is a valid, expected
  output.
- **Review.** A reviewer subagent diffs the exact start-to-end commit range, re-runs the test
  plan, and works an explicit checklist: scope, tests, code quality, honesty of the claims.
  Accept advances the task; reject produces a **code-level** gap-fix list — missing criteria,
  bugs with repro steps, ordered next actions — and the task resets for another iteration.
  After two reject cycles it escalates to the human rather than looping forever.
- **Backpass.** On accept, before the task is truly done, a *separate* planner reviews the whole
  trail — the packet, the lab notes, the review history, the shipped code — and proposes updates
  to the governing documents and distilled lessons. Findings update the specs; they do not rot
  in a closed task's evidence folder. This closeout is what keeps the project-level docs honest
  as reality drifts from the original plan.

Two roles never collapse: the planner (for a clean, auditable planning trail) and the reviewer
(for fresh, adversarial eyes). Every other role can be inlined into one orchestrating agent when
the work is small — but those two stay separate, always.

---

## The economics that surprised us: decorrelated review

The single most valuable — and least obvious — thing we learned is that **the decorrelation that
matters is cross-*provider*, not just "a second pass."** Two instances of the same model family
reviewing each other share blind spots. A genuinely different model has genuinely different
failure modes, and it surfaces defects the first family systematically waves through.

We watched this play out as a near-controlled experiment across a cluster of honesty-critical
tasks. The product code was correct on the first pass essentially every time. What the
decorrelated lane caught was almost always **second-order honesty** — an overclaim in a comment,
a gate that proved "green" *through* the very bypass it claimed to prevent, a "verbatim" that
wasn't quite verbatim. And a specific pattern recurred often enough that we named it:

> **One member of the class is not the class.**

A same-family reviewer would test a claim by exercising *one* representative case — a single
buffer, one failure path, one benign input — see it pass, and accept. The adversarial
cross-provider lane would enumerate the *class* — the non-aligned multi-page buffer, the
structural-failure path, the whole-word rather than mid-word match — and find the real defects
hiding in the members the first lane never tried. "I tried it" is not verification if you didn't
try every form. This is [written up in full here](decorrelated-review.md), including the honest
cost: the decorrelated lane has a real false-positive rate, and running it adds review loops.
Both are worth it. We keep both lanes on anything honesty- or correctness-critical, and when the
lanes disagree we finalize by *fixing the real finding*, never by averaging the verdicts.

---

## The paper trail: decisions and spec-issues

Two disciplines keep the build auditable without anyone having to read every diff.

- **The decision log.** The specs deliberately delegate choices to the implementer — exact patch
  points, wiring mechanics, test-framework shape, packaging. Every such delegated choice goes in
  an append-only decision log: the date, the decision, the alternatives considered, and the spec
  section that delegated it. The trigger is simply *"the spec left this to me"* — if an agent
  catches itself choosing, it logs. This is how a human and the spec author audit the build by
  reading one file instead of hundreds of commits.
- **Spec-issues.** When code reality contradicts a spec assumption — a function signature moved,
  a graph-build path doesn't exist as described, a metadata convention differs — the agent
  **stops and records it**: what the spec assumes, what the code actually does. It implements
  the minimal honest workaround only if blocked, and never silently "fixes" the spec locally.
  The specs are patched by their owner; the filed issues are the input. The rule that makes this
  work is cultural: *never let the code become the undocumented truth.*

---

## Why so many documents (it's the substrate, not overhead)

This project carries roughly four times as much documentation as code. That ratio is not
bloat and it is not an accident — **it is the agent-handoff substrate**, and it is deliberate.

Because canonical state lives on disk and agents are stateless and disposable, the documents
*are* the medium through which work is transferred between one short-lived agent and the next.
A specification a human might leave implicit has to be written down, because the agent that
reads it next has no memory of the conversation that produced it. The decision log, the
per-task packets, the handoff briefs, the lessons — these are what let you kill an agent
mid-task and respawn it without losing the thread. In a human team the equivalent knowledge
lives in people's heads and in hallway conversations; here it must be legible on disk or it
does not exist. Judge the ratio by whether a fresh agent can pick up cold — not by a
code-comment budget borrowed from a different kind of project.

---

## Honest history

The method takes a hard line on honesty, because an AI-driven build has every incentive to
drift toward a flattering record and no human memory to catch it.

- **Red transcripts are committed.** When a gate fails, a review rejects, or a claim is walked
  back, that record stays in the tree. The failures are part of the history, not something
  scrubbed before a demo. A build that only ever shows green is a build you cannot trust.
- **Claims are resolution-bounded.** A measured number is reported with its conditions — as a
  range or mean ± standard deviation, with the environment stated (for us, a noisy shared host
  and network, which we say out loud rather than pretending to clinical isolation). A projection
  says it is a projection; an upper bound says it is an upper bound; "tested" and "expected by
  construction" are never conflated. The [public results](../../RESULTS.md) are written to this
  standard, and a late calibration pass specifically hunted down and bounded the overclaims that
  had crept into the prose.
- **Cited paths must be real.** Every file path cited in committed evidence must resolve to a
  tracked file at that commit — enforced mechanically, so evidence can't point at something that
  lives only on one machine's disk.

---

## The story we're proudest of: from "zero fork" to "maintainable patch"

The head is a fork of llama.cpp, and we cared a great deal about keeping the fork small — a
small patch is easy to rebase onto upstream, easy for a reader to audit, easy to keep honest.
For a stretch we tracked this as a **"zero-fork streak"**: a run of tasks that added value
without editing the upstream tree at all, celebrated in every closeout.

And the streak *ossified into a vow.* Because the scoreboard rewarded not touching the fork, a
tiny patch started to feel like a defeat — while days of hand-reimplementing upstream logic to
avoid that patch felt free. That is exactly backwards on cost. We caught ourselves having spent
two to three days hand-mirroring a single upstream function, branch by branch, to dodge a
roughly thirty-line fork extraction that would have reused upstream's own code byte-for-byte.

The correction — and it is a correction we chose to keep in the public record rather than
quietly erase — is this: **the real goal was never zero fork. It was a small, maintainable
patch, and even that is a cost/benefit stance, not a law.** The metric that matters is the
fork-delta size, how mechanically it rebases, and how legible it is to upstream — not a count of
consecutive tasks without an edit. Every "avoid the fork edit" decision is now a *costed*
comparison: hand-reimplementation plus drift risk plus ongoing sync labor, weighed against patch
lines plus rebase friction. Fork edits stay deliberate and papered — a filed spec-issue, a
decision-log entry, an honest changelog — but the vow is gone.

The result you can see: the head is one tracked patch against a pinned upstream commit —
**16 files, +1235 / −325 lines**, of which the bulk is a mechanical extraction (moving one
MoE-graph function so the head and the workers share it) and the genuinely-new hooks are the
smaller remainder. `apply_fork_patch.sh` reconstructs our exact head tree from a clean upstream
clone and builds it, so the claim is publicly reproducible. The full arc — the streak, the
realization, the reframing — is [written up here](the-fork-arc.md), because the honest version
of that story is more useful than a slogan.

---

## In one paragraph

Treat AI engineering as a *directed* process, not a babysat one. The human says what they want;
the system plans it into reviewable artifacts, executes it in small audited iterations, reviews
it with decorrelated adversarial eyes, and surfaces exactly the decisions that genuinely need a
human. Keep all state on disk so any agent is disposable. Keep the writer and the reviewer
apart, and make the reviewer a different model. Log every delegated decision and every
spec-reality conflict. Commit the red transcripts. Bound every claim by its evidence. And when a
proxy metric starts running the project instead of serving it, notice, and say so out loud.
