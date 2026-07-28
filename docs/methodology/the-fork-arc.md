# The fork arc: how a good proxy became a bad vow

*A satellite of [How Speedwagon-inference was built](README.md).*

Speedwagon's head is a fork of llama.cpp. This is the honest story of how we managed that fork —
including the part where we got it wrong for a while — because the corrected version is more
useful to anyone else forking a large upstream project than a triumphant slogan would be.

## Why the fork size mattered in the first place

The head intercepts MoE-FFN compute inside a modified llama.cpp binary. Any change to the
upstream tree is a liability with a real, recurring cost:

- **Rebase friction.** Every line you change is a line that can conflict when you pull upstream
  forward. A small patch rebases mechanically; a large one turns every upstream release into a
  merge project.
- **Audit cost.** A reviewer — human or upstream maintainer — can read a thirty-line patch and
  understand exactly what you did to their code. They cannot do that with a sprawling fork.
- **Drift risk.** Code you copy out of upstream and modify silently diverges from the original
  as upstream evolves; you now own a stale copy and the bug reports that come with it.

So keeping the fork small was, correctly, a goal. The mistake was in how we *measured* it.

## The proxy that ossified

We started tracking a **"zero-fork streak"**: a run of tasks that added real value without
editing the upstream tree at all. Each closeout announced the current streak length. It felt
great, and it pointed roughly the right direction — most value genuinely *should* live in our
own code alongside the fork, not inside it.

But a celebrated scoreboard becomes a de-facto vow. Once "don't touch the fork" was the thing
being counted and praised, the incentives inverted:

- A tiny fork patch started to feel like a **defeat** — it would end the streak.
- Days spent hand-reimplementing upstream logic to *avoid* that patch felt **free** — they kept
  the streak alive.

That is exactly backwards on cost. The expensive option was being treated as free, and the cheap
option as costly, because the metric only looked at one side of the ledger.

## The concrete moment

The clarifying instance: the worker needs to run the same MoE-FFN math the head runs. Upstream
has exactly one function that composes that graph. The streak-preserving approach was to
**hand-mirror that function** in our own code — porting each architecture branch by hand, keeping
it in sync with upstream forever, and accepting the drift risk. We spent two to three days doing
exactly that.

The alternative we were avoiding was a small fork **extraction**: pull upstream's function out
into a free function with a thin forwarder, so the head and the worker both call *upstream's own
code*, byte-exact by construction, with no second implementation to keep in sync. Roughly thirty
lines of patch. We were spending days of hand-work, and taking on permanent drift risk, to avoid
it — for a scoreboard.

## The correction (kept in the record on purpose)

The reframing, stated plainly:

> The goal was never "zero fork." It was **a small, easily-maintained patch, not a hard fork** —
> and even that is a cost/benefit *stance*, not a law.

What changed in practice:

- **The metric is the fork delta, not the streak.** We report the total patch size, how
  mechanically it rebases, and how legible it is to upstream — and we stopped celebrating
  consecutive-edit-free streaks entirely, because the streak was the thing distorting the
  decision.
- **Every "avoid the fork edit" call is a costed comparison.** On one side: hand-reimplementation
  effort, drift risk, and ongoing sync labor. On the other: the patch lines, the rebase friction,
  and the patch-point ruling from the spec owner. A small patch that kills a large recurring
  hand-maintenance burden is the *point* of having a patch at all — reuse upstream's code instead
  of shadowing it.
- **Discipline stays; the vow goes.** A fork edit is still deliberate and papered — a filed
  spec-issue to the patch-point owner, a decision-log entry, an honest changelog line. What went
  away was the pretense that the right number of fork edits is zero.

## Where it landed

The head is now one tracked patch against a pinned upstream commit:

- **16 files, +1235 / −325 lines** (`git apply --numstat cpp/fork-patches/ff-fork.patch`).
- The **bulk is the mechanical extraction** — moving that one MoE-graph function into its own
  translation unit so the head and the worker share it (this accounts for most of the churn, and
  it is churn that *removes* drift risk rather than adding it).
- The **genuinely-new hooks** — the seam intercept points, the ghost-tensor loader wiring, the
  build-flag plumbing — are the smaller remainder.
- `scripts/apply_fork_patch.sh` reconstructs our exact head tree from a clean upstream clone at
  the pin, proves it byte-for-byte identical, and builds it. The maintainable-patch claim is
  therefore publicly reproducible, not asserted.

One honest footnote on the numbers, because the temptation to round is real: the patch is not "a
22-line patch." That figure describes only the conflict surface in a single file, not the change.
The accurate framing is 16 files and the delta above — say it precisely, or don't put a number
on it at all. That, in miniature, is the whole lesson: a metric is a servant, and the moment it
starts making the decisions, you have to notice and take the wheel back.
