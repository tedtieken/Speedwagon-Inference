# Speedwagon

> Expert-parallel inference for MoE models from 35B to 3T, on whatever hardware you have — e-waste, consumer laptop, or H100. Puts hot experts in fast memory and cold experts wherever there's room: VRAM, RAM, NVMe, or a cluster of machines on the local network.

Speedwagon was built to run **Inferkenstein** — Ferkie for short — a dumpster-grade sub-super mini-cluster of DDR3 servers and retired V100 and P100 cards and occasionally a 3090, sewn together with 1GbE and salvaged 56Gb InfiniBand. Speedwagon is the software that makes it run at interesting speeds.  Aside from the power bill, Ferkie was inexpensive to build.

**Frontier intelligence at interesting speeds, on interesting hardware, via expert parallelism.**

Hundred Billion and Trillion-parameter MoE models are designed to run on a full rack of GPUs, usually 8xH100s or better.  But that same model could run on far, far less glorified hardware at usable speed because only a fraction of the model fires each token and the same fraction fires most of the time. That's sparsity plus a power law, and these form the core of the exploitable physics of expert parallelism. Exploiting expert parallelism on interesting hardware (especially over a network), requires simultaneously solving about half a dozen interrelated hard problems.  To our knowledge nobody has solved all of them together  in a single package yet, so we wrote Speedwagon. 

Speedwagon assembles VRAM, RAM, NVMe, and networked computers' VRAM, RAM, NVMe into a swarm topology and helps you build a deployment that is fast-if-not-optimal for the assets you give it (fast as in "close to as fast as possible" given the hardware, we can't change physics for you) 

Speedwagon is modular by design, but builds its primary core on llama.cpp.  Because of this, it inherits llama.cpp's extraordinarily broad model and hardware support.  


**v0.1 is a research-grade proof of concept.** It is running today, proven on Qwen3.5-35B and 397B under CUDA on Linux, with further model and hardware testing ongoing. While the system is human-designed and human-directed, the v0.1 proof-of-concept code is entirely machine-written. Despite a 1.9 ms/layer routing bug, many topologies are materially faster than stock llama.cpp at prefill; Speedwagon is generally slower than llama.cpp on decode, because of that same bug. Think of the current library as an experimental capacity play. Comparative numbers, wins and losses both, are below.  Speedwagon v0.1 is a one man, many agents side project - any use of the word we is out of habit from working on teams - It's just me right now.   

> **The logo is an old pickup going faster than it has any business going.** That's the idea in visual form. The truck is your hardware, Speedwagon is what lets it go faster than it was ever intended to go.  
![Speedwagon](docs/images/speedwagon_logo.png)

---

## What Speedwagon does

- **Built for MoE physics.** It separates the always-active *dense head* — attention, routing, shared experts, all the stateful, model-specific math — from the high-sparsity *routed expert* weights. The head it leaves to upstream libraries; the experts are where it works, because that is where the exploitable structure lives: sparsity, hotness, power-law skew, predictability.
- **One big pool of memory.** Speedwagon assembles local and networked VRAM, RAM, and NVMe into one swarm topology and solves for a deployment that's fast-if-not-optimal for the assets you give it.
- **Per-Expert Placement.** The placement unit is the individual expert, not the fused tensor/layer — so the cold tail can be split off *within* a layer and pinned to slow storage. 
- **Inherits llama.cpp's breadth.** v0.1 builds on llama.cpp, so the extraordinary range of models and hardware is the starting lineup, not a roadmap item.  NB: broad coverage of model architectures is built, testing each of them is part of the v0.2 release
- **Patch, not fork.** Changes to a parent engine are written as small patches — "cutting a seam" — so as the upstream library progresses our pin can move forward fast: upstream fixes flow into our work, and we move forward with it. Seams are planned for Transformers, vLLM, and SGLang/KTransformers.  A seam into vLLM is being tested as part of an attempt to get Kimi K3 running on Ferkie day 0/day 1.
- **Modular by design.** Seam, protocols, planners, and expert kernels are loosely coupled: expert backends, placement algorithms, and prediction algorithms each progress independently.
- **Open protocols.** REOP (Remote Expert Operation Protocol), SMP (Swarm Management Protocol), and a portable hotness-profile format are proposed as independent, versioned specs — so a parent or expert library can adopt Speedwagon-compatible expert backends/mechanics without depending on Speedwagon.
- **Makes e-waste interesting.** HBM2 cards like the P100, DDR3, DDR3-era servers — hardware nobody else wants becomes a viable tier once the cold experts have somewhere cheap to live.

---

## The opportunity: five kinds of sparsity


A frontier MoE model is sparse in five distinct ways. Sparsity isn't one number — it's a cascade. Each level is hidden inside the one above it, each has different physics, sets different budgets, and has different opportunities to exploit system topology for speed at lower cost.

![The five sparsities of a frontier MoE model](docs/images/fig-sparsity-v3.svg)

**Sparsity 1 — most of the model is asleep.** The headline numbers 397B-A17B tell the story of the first sparsity plainly.  Frontier MoE runs 19:1 to 33:1 total-to-active, and the ratio is widening every generation. The total parameters set the storage budget, how much space you need to store the whole thing.  The active parameters set the bandwidth budget, how many tokens per second you can generate given the speed of your storage (when bandwidth bound, e.g. decode).  **This is the headline sparsity, but it is only the first layer.**

**Sparsity 2 — half of what is awake is always awake.** A third to a half of active parameters fire on every token regardless of input: attention, the router, the shared experts, the embeddings. We call that the **dense head**. This sets the **VRAM floor**, and the floor is surprisingly low even for enormous models — typically 4 to 17 GB at Q4 with cache, one consumer card even for a Trillion parameter model. For single concurrency, you need exactly one good GPU. Everything after that can be various stripes of junk. We have run a ~21 GB model off a ~2.5 GB head-resident footprint, with the routed-expert tier living on other boxes; the head is small in practice, not just on paper.  

**Sparsity 3 — the routed experts are far sparser than the headline.** Set the head aside and the remaining 97–99% of the weights run 32:1 to 64:1. Active experts determine **how much should live somewhere hot**. Ideally all of the hot experts and a few of the warm ones will be SOMEWHERE with fast VRAM, but it doesn't have to be a modern card, or the same cards as the dense head.  If we were able to perfectly predict what experts would be activated we wouldn't even need space for most of the cold tail. Sparsity 3 is what makes NVMe and network tiers worth having. It is also why a 1GbE link that sounds absurd for inference can actually work — dispatch moves kilobytes of activation, never gigabytes of weights - at these payload sizes, latency tends to dominate.

**Sparsity 4 — some experts are very hot, others are very cold.** Activations within a domain or a single request follow a power law (often a steep one), and this is the one that turns a slow tier from a liability into cheap insurance.  The activation pattern determines **how much can live somewhere cold, and how much a cold tier slows us down.**  Across three separate traces of our own the **coldest 30% of experts drew roughly 1% of all activations** (0.24–1.1% depending on the trace and how densely it was sampled). The hottest 10% drew nearly 80%.  Putting those 30% over 1GbE or onto NVMe can have a very small overall penalty, because it is rarely paid.  

**Sparsity 5 — different conversations about the same topic activate similar experts.** The hotness profile stays reasonably constant within a domain - Python programming and french cooking activate different experts. Two conversations about french cooking both activate very similar experts.  At single concurrency this is trivially, if incompletely, exploitable by loading the profile of your last conversation.  In the future conversations could theoretically be profiled and the hot-set adjusted to match the domain.  Or, in high concurrency environments routed to a box with an "expert lake" that is tuned for that conversation.  Because expert lakes only need fast VRAM/RAM, domain-specific expert-lakes boxes could be a valuable second act for end-of-life GPUs whose FLOPs are obsolete but whose memory bandwidth is not.  



### The sparsities, per model

Sparsities 1, 2, and 3 can be read off of a model's config directly: total:active, the head split, the expert ratio. Sparsities 4 and 5 don't appear here because neither is a fixed property of the model; they have to be measured.

| Model | Total | Active | Total:active | Dense head | Experts* (total) | Experts* (active) |  **Within Expert Pool Sparsity** |
|---|---|---|---|---|---|---|---|
| DeepSeek V4-Flash | 284B | 13B | 22:1 | **6.5B** | 277B | 6.5B | **43:1** |
| Qwen3.5-397B-A17B | 397B | 17B | 23:1 | **9.5B** | 387B | 7.5B | **51:1** |
| GLM-5.2 | 744B | 40B | 19:1 | **17.4B** | 725B | 22.6B |  **32:1** |
| Kimi K2.6 | 1.0T | 32B | 31:1 | **10.9B** | ~989B | 21.1B |  **48:1** |
| DeepSeek V4-Pro | 1.6T | 49B | 33:1 | **24.8B** | 1547B | 24.2B |  **64:1** |
| Kimi K3 *(prov.)* | 2.8T | ~100B | ~28:1 | ~50B | ~2.75T | ~49B | **56:1** |

Experts* = Routed Experts.  Shared experts are always active so we include them in the dense head.

The dense head is typically a third to a half of active parameters.

128K context, Q4 weights, FP8 KV. The **dense head** column is what must stay resident on a fast card; everything else can be tiered outward.

| Model | Weights (Q4) | KV/state | **Dense head** | Expert weights (all tiers) | Total |
|---|---|---|---|---|---|
| DeepSeek V4-Flash | 3.6 GB | 0.7 GB | **4.3 GB** | 152 GB | 157 GB |
| Qwen3.5-397B | 5.2 GB | 2.2 GB | **7.4 GB** | 213 GB | 220 GB |
| GLM-5.2 | 9.6 GB | 7.2 GB | **16.8 GB** | 399 GB | 416 GB |
| Kimi K2.6 | 6.0 GB | 4.6 GB | **10.6 GB** | 558 GB | 569 GB |
| DeepSeek V4-Pro | 13.6 GB | 1.0 GB | **14.7 GB** | 851 GB | 866 GB |
| Kimi K3 *(prov.)* | ~27.5 GB | ~2.2 GB | **~29.7 GB** | ~1510 GB | ~1525 GB |

Excluding K3, every frontier models' dense head — weights *and* cache — fits on one used 3090 at Q4; K3 needs a 32 GB card or a two-card split.  Meanwhile 150 GB to 1.5 TB of expert weights goes anywhere you can find room. That gap is the entire business.

*(A concurrency-8 table and the attention-architecture analysis it exposes — why KV, not parameter count, decides whether you can serve a swarm — live in [RESULTS.md](RESULTS.md). Method, assumptions, and the K3 provisional derivation are there too.)*

---

## The architecture of Speedwagon: a seam and eight other core components

Speedwagon is built to exploit the sparsity in expert parallel inference, and our architecture mirrors that fact.  At its core, we've chosen to lean into Sparsity 2 - the dense head and routed experts have different physics.  Because the dense head has different physics, it also has different code - which is to say, code that is not ours.  We focus on the expert parallel part of the problem, optimizing routed experts, and leave the always active dense head to "parent inference libraries" - notably and primarily llama.cpp but also vllm and more in the future.  

The dense head is where the majority of model to model variety and the majority of inference complexity exists.  It is stateful, mathematically intricate, and every model does it differently — Multi-head Latent Attention, sparse-attention indexers, compressed and hyper-connected residuals, gated linear attention interleaved with full attention, delta attention reaching back across a 90-layer stack. Each carries its own cache or recurrent state, its own positional scheme, its own numerical care. Getting a head graph correct is months of work, and it is *different* work for every new model.  The parent libraries do this work, they do it well, and we are EXTRAORDINARILY grateful to them for their work.

A routed expert, however, is mathematically quite simple.  It is approximately three matrix multiplications - gate, up, down.  A routed expert is stateless, and so far identical in core shape with *minor* variation across all of the current popular MoE models we've inspected.

Experts are VERY interesting topologically, but frankly, pretty boring mathematically (at least in comparison to what happens in the dense head).  

Rather than reimplement head graphs that upstream projects already maintain — and will keep maintaining for every architecture that ships — Speedwagon cuts a **seam** into the parent library, lifts the activation out at the MoE boundary, and dispatches the expert compute to wherever the weights live. The remote worker runs the FFN currently via a ggml kernel built to mirror llama.cpp so there is no second numeric implementation to keep in sync and the remote expert is byte-for-byte the same math the head would have run locally.

Statelessness is more important than it may first appear. Because an expert holds nothing between calls, it can be evaluated anywhere, by anyone, twice if convenient/necessary. That is what makes remote dispatch safe, what makes a fastest-of-N strategy intriguing rather than a race, what makes a dropped node a retry instead of a lost sequence, and what makes placement **quality-neutral by construction**: moving an expert to a slower tier changes when the answer arrives, not what it is (with certain asterisks for rounding, architectural and mathematical differences)

![The Speedwagon seam: intercept, dispatch, reinsert](docs/images/fig-seam-v2.svg)


### The Per-Token Hot Path
The critical path. Every millisecond here is visible to the user.

1. **Intercept** — cut the activation out of the parent library at our seam, reinsert the result on the way back.
2. **Dispatch** — send the activation to whichever box holds the expert, result back. Kilobytes on the wire.
3. **Compute** — run the expert kernel. Fast, stateless.

### The Warm Path
Runs in the background, non-blocking, to keep the hot path fast.

4. **Profile** — watch which experts actually fire, how often, and in which patterns.  Store the hotness profile and activation information. 
5. **Place** — given the hotness profile of the given task/model and the physics of the swarm, solve for which expert lives on which tier, given those numbers and this fleet. v0.1 only on startup.  v0.2 and later will begin to re-solve live when the drift is worth the move.
6. **Anticipate** — predict which experts will be activated next, preload.  (not in v0.1)

### The Control Plane
Setup and management to get a swarm running.

7. **Swarm setup and management** — discover the boxes, enroll them, tiers, establish the fleet, heal it when a box drops.
8. **Split and Verify** — shard the weights into individual experts for distribution out to remote boxes, check the hashes.  (required in v0.1 even for all local topologies, will become optional for all local topologies before v1.0)
9. **Topology profiling** — run the fabric under load to find the binding constraint. The real limit only appears when traffic moves.


### Modular design 

By decomposing the problem of expert parallelism into parts, progress can be made on one part at a time independent of the rest and shared.  Seams can be cut into other engines. Expert kernels can be HEAVILY optimized for individual cards (work that is ideally suited for an auto-research loop). Placement, prediction and routing are swappable algorithms. REOP and swarm management are open shared protocols, anyone working on an inference library or expert swarm can pull them in cheaper than doing the work from scratch.  And the hotness and placement maps are also an open, versioned shared format intended for sharing and collaboration.


### Speedwagon requires a parent library / head engine (the seam is portable)

Speedwagon is an expert backend, not a full inference engine; it layers into a parent inference library / head engine through the seam - it cannot and does not work without a parent library.  

| Head engine | Seam status | What Speedwagon adds | Source |
|---|---|---|---|
| **llama.cpp** | **shipped (v0.1)** — fork patch rides `ff_build_moe_ffn` | expert-ID placement + swarm; the measured results above | this repo |
| **Transformers** | **prototyped end-to-end** *(preliminary, uncommitted)* — Moonlight-16B served over REOP, ~420 LOC of new seam code, remote path **1.79× faster** than in-process eager | future day-0 head for new archs before a hard-fork loader exists | `lane-c-prototype-results.md` |
| **vLLM** | **prototyped end-to-end** *(preliminary, uncommitted)* — day-0 library for Kimi K3 attempt + formula source on rented Hopper; seam PoC conditional | reference tokens/activations; a distributed-serving demo | `lane-b-vllm-SUMMARY.md` |



---

## How Speedwagon compares 

Speedwagon treats the whole memory hierarchy as one topology — VRAM, system RAM, NVMe, remote VRAM/RAM/NVMe, a recycled box on 1GbE — with gradients of latency, bandwidth and capacity, and solves for which expert lives where.

Most existing libraries do some of this, some existing libraries do most of this, none that we are aware of do all of it.

Stock llama.cpp can distribute a model via -ot and even over a network via rpc, but its natural unit is a whole model layer.  Because a standard GGUF fuses each layer's routed experts into three tensors, the finest split stock can express is "these three per-layer tensors here, those three there." It cannot currently say *expert IDs 44–277 local, 278–511 remote, within a single layer*. Speedwagon can, because that is its native placement unit.

Because Speedwagon places individual experts, it can put the cold tail — the 30% that draws 1% of traffic — on the slow tier and keep it there, so distributed decode barely touches the wire. Stock's whole-layer remote tier executes on *every* token. Same hardware, same model; a granularity the competition cannot express is the difference.

![Per-expert placement vs whole-layer granularity](docs/images/fig-granularity-v2.svg)

Full comparison table pending: Speedwagon vs llama.cpp, ik_llama.cpp, vLLM, KTransformers, Colibri, and DS4.


---

## Results / Does it actually work

Yes, with caveats. Results below are vs Llama.cpp on matched topologies. Speedwagon v0.1 predominantly wins prefill and mostly loses decode due to a 1.9ms/layer routing bug which is present in all Speedwagon results below.  In topologies that heavily benefit from hotness tiering (first one below) Speedwagon is able to outrun stock llama.cpp decode despite the router bug. 

See [RESULTS.md](RESULTS.md) for exhaustive benchmarking campaign writeups.


### 397B with 100B of cold experts remote over 1GbE (T5-B)

| Cell (Qwen3.5-397B Q4) | Prefill tok/s | Decode tok/s |
|---|---|---|
| Speedwagon hotness tiering on 2 GPUs, warm on cpu, 100B cold on remote CPU | **18.19 ± 1.18** | **4.78 ± 0.07** (n=5) |
| Stock matched approximately (`-ot` and rpc ) | 9.79 ± 0.74 |  3.11 ± 0.11 (n=5) |

*1.9ms/layer router bug present in this result for Speedwagon*

Interconnect between boxes was 1GbE, semi-segregated.

Speedwagon placed the 16 hottest experts per layer on GPU0, next hottest 28 experts per layer on GPU1, 233 warm experts per layer on local cpu, and the 233 coldest experts per layer remote. Stock -ot was used to match the memory usage as closely as possible but could only place full layers: 2 layers on GPU0, 3 layers on GPU1, 28 layers on local cpu and 27 layers on remote cpu.  


### 397B on R720 with experts on CPU (T2)

This isn't an interesting topology, but it is our check of how we perform on exact matched circumstances vs Stock Llama.cpp

| Cell (Qwen3.5-397B Q4) | Prefill tok/s | Decode tok/s |
|---|---|---|
| Speedwagon | **13.79 ± 1.95** | 3.01 ± 0.23 (n=3) |
| Stock (`--cpu-moe`) | 10.51 ± 1.37 | **5.00 ± 0.07** (n=3)|

*1.9ms/layer router bug present in this result for Speedwagon*


### 397B on a datacenter box — 1× H100 80 GB, 2026-07-25

To check the wins are not an artifact of old hardware, the same model and placement ran on a rented H100 node.

| Cell (Qwen3.5-397B Q4) | Prefill tok/s | Decode tok/s |
|---|---|---|
| Speedwagon — expert-ID hot tier in HBM3 | **61.3** | 10.5 |
| Speedwagon — all experts in DDR5 | 49.1 | 9.7 |
| Stock — free peak (`--n-cpu-moe` sweep) | 44.1 | **25.6** |

*router bug present in this result for Speedwagon, timing not sufficiently profiled to state effect*


### 397B on 3090: Extreme NVMe Spill:  Dense head on VRAM, 61GB of RAM and NVMe for experts

This is the capacity play past its logical extent: **Qwen3.5-397B-A17B Q4_K_M is ~240 GB on disk (~217 GB of it routed experts)** — it does not fit any single tier of a **61 GB-RAM** box. We put the 6.5GB dense head on the 3090 and split the 30,720 expert shards across RAM and NVMe. It runs, slowly, and produces correct tokens.

| Config | decode tok/s |
|---|---|
| Head on 3090 GPU, expert weights tiered RAM + NVMe - pure random placement | 0.0275 |
| Head on 3090 GPU, expert weights tiered RAM + NVMe - same prompt 3x (simulated perfect prediction) | **0.244** |

*router bug present in this result for Speedwagon, though almost definitely noise at these speeds*

> Additional results - including the full trajectory as we developed from a 1.8 tok/s naive worker to the measured seam, and every limitation stated plainly — are in **[RESULTS.md](RESULTS.md)**.

---

## What came before us

A regrettably incomplete list, with apologies for the inevitable omissions.

**llama.cpp** is the foundation the first version is built on; that we can run so many models on so much hardware is downstream of their work, not ours. **Dwarf Star 4 and Colibri** showed the size of the opportunity in Gen5 NVMe as a storage tier and the opportunity in "painfully slow, no GPU, but it *runs*." And **DanceMoE** ([arXiv 2508.12851](https://arxiv.org/abs/2508.12851)) was the first hard external evidence I found that activation-aware placement across network might be a real frontier and not a private delusion - had I not found the paper two weeks into the project I might not have had the stamina to complete the subsequent four months of work that were required to bring this library to life.

---

## Roadmap

v0.1 is a proof of concept. The path from here is deliberately staged: performance first, then usability, then the long-term discipline that makes an open-source project outlive its author.

- **v0.2 — performance and prediction.** Fix the routing bug, GGUF-cut efficiencies, and other performance work. Live migration of placements. Prediction infrastructure and the master planner. Concurrency 2–8 testing.
- **v0.3 — usability.** Make the CLI genuinely usable by humans.
- **v0.4 — onboarding.** A TUI and guided setup.
- **v0.5 — durability.** Modularity and long-term maintainability review.
- **v0.6 — cleanup.** Bug hunt and dead-code hunt.
- **v1.0 — stability.** A stable interface and long-term open-source practice — every code change except security fixes lands through a reviewed pull request, maintainers included.

---

## Getting Started

v0.1 is a proof of concept.  It is highly suggested that if you want to use the library you have a coding agent read [README-FOR-ROBOTS.md](README-FOR-ROBOTS.md) and guide you through the process.  It is not yet suggested for solo-human consumption.  

Full walkthrough, swarm templates, correctness verification, and troubleshooting are in the [quickstart](docs/quickstart.md), [full-start](docs/full-start.md) and [how-it-works](docs/how-it-works.md) docs. If you are using a coding agent, have them read [README-FOR-ROBOTS.md](README-FOR-ROBOTS.md).  The eleven specification documents under `docs/specs/` are the authoritative reference for implementers.  Records of our testing and benchmarking to date are available in [RESULTS.md](RESULTS.md).

Any bugs or issues you find, please file them at github.com/tedtieken/speedwagon-inference/