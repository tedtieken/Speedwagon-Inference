# Decorrelated review: the economics of a second model

*A satellite of [How Speedwagon-inference was built](README.md).*

The most counterintuitive thing we learned building this system is that **a review is only as
good as the correlation between the reviewer's blind spots and the writer's.** Two instances of
the same model family — even with different prompts, different temperatures, a fresh context —
tend to miss the same things, because they fail the same ways. The fix is not "review harder."
It is "review with a genuinely different model."

## Why cross-provider, specifically

The method already separates the reviewer from the writer as a hard rule. But separation of
*role* is not separation of *failure mode*. When the same family reviews its own family's work,
you get a diligent second read that shares the first read's instincts about what could go wrong —
and therefore shares its instincts about what to skip.

A different provider's model has been trained differently enough that its failure modes are
genuinely decorrelated. It flags things the first family finds unremarkable. In our experience
this is the difference between a review process that catches surface bugs and one that catches
the second-order defects that actually survive to production: the overclaim in a comment, the
gate that reports success *through* the bypass it's supposed to prevent, the "verbatim" copy
that quietly diverged, the guard verified against one input when the claim covered a whole class.

## "One member of the class is not the class"

The recurring pattern, and the one worth internalizing:

A same-family reviewer verifies a claim of the form "X cannot be bypassed / X handles all
cases / X matches exactly" by exercising **one representative case**. It picks a single buffer,
runs it, sees the expected result, and accepts. The trouble is that the claim was about a
*class* of cases, and one member passing tells you almost nothing about the rest.

The decorrelated lane, coming in adversarial and without the first lane's confirmation mindset,
**enumerates the class**: the aligned buffer *and* the non-aligned multi-page one; the success
path *and* the structural-failure path; the mid-word near-match *and* the live whole-word
benign use; the CLI bypass form *and* the environment-variable form *and* the PATH form *and*
the symlink form. Repeatedly, the defects were hiding in exactly the members the first lane
never tried. "I tried it" is not verification if you didn't try every form; a bypass claim is
only as verified as its least-tested surface.

The discipline that falls out of this: any claim of the shape "cannot be bypassed / structural
guarantee / fail-closed / matches exactly" gets its attack surfaces *enumerated and each one
actually run*, expecting a hard failure on each — and a passing test suite is treated as suspect
until you've confirmed the positive assertion isn't proving success through the very thing it
claims to prevent.

## The asymmetry you have to accept

The decorrelated lane is not free, and pretending otherwise would be dishonest:

- **It has a real false-positive rate.** A different-provider reviewer flags things that turn
  out not to be problems — an annotation it "broke" only under an input no real caller would
  pass, a severity read that's too hot. This is the cost of its different instincts.
- **But its false positives are cheap.** You dismiss them, or you absorb them — often the
  "fix" for a non-problem still leaves the tree slightly cleaner. Dismissing a false positive
  costs one read; shipping a real defect costs far more.
- **Its real-defect recall is what pays.** It only has to catch a genuine defect occasionally to
  come out ahead, and on honesty-critical work it caught them consistently — usually the
  second-order honesty issues the same-family lane had already waved through.

So the rule is: **do not down-weight the decorrelated lane for its noise.** The noise is the
price of the signal, and the signal is defects nothing else in the process would have caught.

## The cost in loops, and why it's worth it

Running a decorrelated lane adds review cycles. The different-provider finding typically lands
*after* the same-family lane would have accepted — so a two-lane split adds roughly one extra
writer pass to fix what the second lane surfaced. We budget for that. It is tiny next to
shipping the defect, especially on anything touching correctness or the honesty of a claim.

Two further rules make the loops pay off rather than just multiply:

- **No lane closes the task alone.** When more than one review lane runs, acceptance is not
  finalized until *every* lane's verdict is in, and the orchestrating layer — not the
  first-returning lane — makes the call. An early accept is provisional until the decorrelated
  lane confirms it. The decorrelation property is worthless if the fast lane closes the task
  before the slow lane can dissent; we learned this when a premature accept was reversed by a
  decorrelated lane that then found a real leak.
- **Finalize by fixing, not averaging.** When the lanes disagree, the resolution is to fix the
  real finding — never to split the difference between two verdicts.

## The bottom line

Cross-provider review is what let a low-resource period stay nearly as productive as a
full-resource one: a cheaper, noisier, differently-blind reviewer that reliably finds the
defects the expensive same-family reviewer misses. Keep both lanes on honesty- and
correctness-critical work even when it costs loops. Tolerate the false positives. And remember
that one member of the class is not the class.
