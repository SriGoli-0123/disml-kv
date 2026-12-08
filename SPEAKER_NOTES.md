## Slide-by-Slide Speaker Script

---

### Slide 1: Title & Main Takeaway 
* **Spoken Script**:
  > "Hello everyone. Today our team—Sri, Vedang, Rimpa, and Chay—is presenting our project: **Access-Aware KV-Cache Sharing for Resource-Constrained RAG Serving**.
  > 
  > The core takeaway of our work is straightforward: in shared enterprise AI assistants, we demonstrate how to eliminate 100% of timing side-channel data leaks, while cutting user response latency in half and nearly doubling serving throughput under tight GPU memory limits."
* **Key Takeaway**: Caching does not have to force an all-or-nothing choice between privacy and performance.

---

### Slide 2: Background & Motivation 
* **Spoken Script**:
  > "Let’s start with why this problem exists in practice.
  > 
  > In an enterprise, hundreds of employees ask a shared AI assistant questions based on internal company files. Some documents are public, like general employee handbooks; some belong to specific teams, like HR or Engineering wikis; and some are strictly private to one person.
  > 
  > When an LLM reads these long documents, it does heavy math to 'prefill' the context and saves its mental notes in fast GPU memory called the **KV Cache**. If 50 employees ask questions about the exact same company handbook, re-reading that handbook 50 times from scratch is slow and wastes expensive GPU compute.
  > 
  > But existing engines like vLLM give us an 'all-or-nothing' choice:
  > - **Option A: Share the cache with everyone.** This gives great speed, but it creates a dangerous security hole called the **'Stopwatch Attack'**. If an attacker asks a question quoting a secret document and the AI replies in under 20 milliseconds, the attacker knows that confidential file was recently loaded into cache by someone else!
  > - **Option B: Lock every user in their own private box.** This stops the attack, but now users can’t even share the public company handbook. GPU memory fills up duplicating the same text over and over.
  > 
  > Our motivation is: **Can we safely share cached documents across authorized users based on document permissions, without any timing leaks?**"
* **Key Takeaway**: Existing engines force an unacceptable trade-off between privacy leakage and GPU waste.

---

### Slide 3: Research Problem & Research Questions  
* **Spoken Script**:
  > "This brings us to our formal research problem: Given multi-user RAG requests where documents carry access control lists (ACLs), how can the serving system maximize authorized cache reuse under a fixed GPU budget, while guaranteeing zero leaks and preserving answer quality?
  > 
  > We break this down into three core research questions:
  > - **RQ1:** Can access-aware cache scopes speed up serving compared to safe per-user isolation, without allowing unauthorized cache hits?
  > - **RQ2:** Can we reorder retrieved documents to get more cache hits without hurting the model’s answer accuracy?
  > - **RQ3:** Under what document sharing rates and GPU cache sizes does this approach provide the biggest real-world benefit?"
* **Key Takeaway**: We evaluate security, throughput, and answer quality jointly.

---

### Slide 4: Key Technical Challenges  
* **Spoken Script**:
  > "Solving this is fundamentally hard for four reasons:
  > 
  > First, **Prefix Inheritance (C1)**. Transformers read left-to-right. Every word's cache depends on all the words that came before it. If you put a public document *after* a private document, that public document is now contaminated by private context. You can't safely share it anymore.
  > 
  > Second, **Security and reuse pull in opposite directions (C2)**. Global sharing is fast but leaks; user isolation is safe but slow. Existing engines only salt the whole request, but a real RAG prompt mixes multiple trust levels inside a single prompt.
  > 
  > Third, **Cache order conflicts with search rank (C3)**. If we push public documents to the front to share them, we push the most relevant document into the middle. In AI literature, this causes the well-known **'Lost-in-the-Middle'** problem—the model loses focus and gives wrong answers.
  > 
  > Finally, **Memory Pressure (C4)**. In small GPU caches (1 to 2 gigabytes), requests constantly compete for space, causing cached blocks to get evicted before they can even be reused."
* **Key Takeaway**: Causal attention and retrieval ranking naturally fight against safe cache sharing.

---

### Slide 5: System Architecture: End-to-End Workflow
* **Spoken Script**:
  > "Here is our overall architecture, split into two cooperating stages.
  > 
  > On the left is our **Trusted Middleware**. When a user sends a query, we filter out documents they aren't allowed to read. Then, we calculate the overlapping permissions token by token: Public combined with Group stays Group; Group combined with Private becomes Private. Permissions monotonically narrow.
  > 
  > Then, we arrange the prompt with our smart ordering policy, which we'll explain in a moment.
  > 
  > On the right is the **Serving Engine**. We built a custom plugin for vLLM that intercepts the cache hash at scope boundaries. It injects a server-derived cryptographic stamp—an HMAC salt. 
  > 
  > Because these salts are derived from the permissions, users who share the same permissions get the same hash and share cache blocks. An unauthorized user gets a completely different hash and is physically separated into a different cache space."
* **Key Takeaway**: Middleware calculates effective ACLs; the vLLM plugin enforces cryptographic boundaries at token barriers.

---

### Slide 6: Core Technical Ideas
* **Spoken Script**:
  > "Our solution relies on two key technical ideas:
  > 
  > **Idea 1: Multi-Scope Keyed HMAC Boundaries.** 
  > Instead of one salt for the whole prompt, we place fixed 64-bit HMAC barriers exactly where permissions narrow. Everything after that barrier inherits the stricter permission. It's completely automatic, block-aligned, and runs on the server.
  > 
  > **Idea 2: Relevance-Anchored Ordering (Policy B6).** 
  > How do we get long shared prefixes without hurting answer accuracy? 
  > We build a **canonical shared prefix** at the very front of the prompt using frequently repeated shared documents. But then, we take the top-2 most relevant documents for that specific question and **anchor them right before the query at the end**.
  > 
  > This completely decouples caching from accuracy: the front of the prompt gives us high cache reuse, while the back gives the LLM the exact context it needs to answer correctly."
* **Key Takeaway**: Keyed HMACs create safe boundaries; Relevance Anchoring solves the Lost-in-the-Middle trade-off.

---

### Slide 7: Policy Spectrum: Baselines and Proposed Methods 
* **Spoken Script**:
  > "To evaluate this rigorously, we implemented and compared 8 distinct policies across the spectrum:
  > - **B0** is our cold baseline: caching is completely disabled.
  > - **B1** is standard safe per-user isolation: each user has their own salt.
  > - **B2** divides prompts into two coarse buckets: shared system prompt versus private user text.
  > - **B3** is our multi-scope scoped hashing, keeping documents in normal search retrieval order.
  > - **B4** sorts documents broad-to-narrow: public first, then group, then private.
  > - **B5** puts popular shared documents in a canonical order at the front.
  > - **B6 is our proposed policy**: canonical shared documents at the front, plus the top-2 relevant documents anchored right next to the question.
  > - Finally, **UB** is unrestricted global sharing, which acts as our theoretical upper bound for speed, but is completely insecure."
* **Key Takeaway**: We benchmarked the entire design spectrum from zero-sharing to unrestricted sharing.

---

### Slide 8: Implementation Details & Security Hardening
* **Spoken Script**:
  > "We implemented this on an NVIDIA A100 GPU on the ASU SOL supercomputer, serving the **Qwen2.5-7B-Instruct** model under **vLLM 0.29.0**.
  > 
  > Our plugin hooks directly into vLLM's RadixCache. It requires zero custom CUDA kernels or engine recompilations.
  > 
  > Importantly, our design directly addresses a real-world vulnerability: **CVE GHSA-wpww-v874-ph2p**. In stock vLLM, users could submit massive salt strings that exhausted the CPU scheduler. In our system, the client never controls the salt. The server derives fixed 64-bit HMACs, and if any salt is malformed, the system automatically fails closed into strict user isolation."
* **Key Takeaway**: Zero CUDA modifications required, with built-in defense against known vLLM denial-of-service vulnerabilities.

---

### Slide 9: Experimental Setup and Workload Matrix
* **Spoken Script**:
  > "For our experiments, we used the **HotpotQA** multi-hop reasoning dataset with real Wikipedia passages and a BM25 retrieval index. We simulated 20 enterprise users across 5 departments.
  > 
  > To test real resource constraints, we enforced strict hardware memory caps on the GPU: **1 GiB, 2 GiB, and 4 GiB** of KV cache.
  > 
  > We ran a full factorial sweep: 4 document sharing rates, 3 ACL mixes, 2 concurrency levels, and all 8 policies. In total, we executed **192 live GPU runs on the A100**, serving **76,800 live inference requests** and processing over **144 million prompt tokens**."
* **Key Takeaway**: Large-scale live GPU validation across 192 configurations using real models and real QA data.

---

### Slide 10: Experimental Result 1: Side-Channel Elimination 
* **Spoken Script**:
  > "Now for the results. Our first test is security: can an unauthorized attacker detect that a victim asked about a private document?
  > 
  > Here is the visual proof. On the left, in stock vLLM global sharing, the attacker gets an instant warm response. On the right, in our scoped hashing system, the attacker is completely blocked and forced into a cold prefill."
* **Key Takeaway**: High-level visual proof showing the attack working under global sharing and completely failing under scoped hashing.

---

### Slide 11: Experimental Result 1: Blocking the Timing Probe
* **Spoken Script**:
  > "Let's look at the exact numbers on this slide.
  > 
  > In stock vLLM (**UB**): When the victim asks a private question, cold latency is 128 ms. But once cached, warm latency drops to 18 ms. When the attacker sends a probe without permission, the attacker gets a cache hit in **20 out of 20 probes (100% leak)** with an 18 ms response time! The vulnerability is real and reproducible.
  > 
  > Under our scoped hashing policies (**B3 to B5**): The victim gets the exact same 18 ms warm speedup when authorized. But when the unauthorized attacker probes the system, they get **0 out of 20 hits**. The engine forces a full cold prefill of ~137 milliseconds.
  > 
  > As a positive control, when an authorized user holding the valid salt queries the cache, it hits 20 out of 20 times. This proves authorized users get full speedups, while unauthorized attackers learn nothing."
* **Key Takeaway**: 100% leakage under stock vLLM APC; strictly 0% leakage under scoped HMAC hashing.

---

### Slide 12: Experimental Result 2: Latency and Throughput Scaling
* **Spoken Script**:
  > "Next, how does this affect serving speed and system capacity?
  > 
  > This figure shows live A100 benchmarks under a 4 GiB cache at concurrency 16.
  > 
  > Notice the black line at the top: that is safe per-user isolation (**B1**). Because users cannot share documents, its cache hit rate stays stuck at 4.9%, its latency stays high at 1,455 ms, and throughput stays at 8.6 requests per second.
  > 
  > Now look at the green and blue curves: those are our policies, **B5 and B6**.
  > As the document sharing rate increases to 75%:
  > - Cache reuse surges to **49.1%**.
  > - First-token response latency drops by **57%**—down from 1,455 ms to **621 ms**.
  > - Serving throughput nearly doubles from **8.6 to 15.5 requests per second**.
  > 
  > Our system delivers almost the exact same efficiency as the insecure global upper bound, but with 100% security."
* **Key Takeaway**: B6 cuts latency by 57% and doubles throughput under realistic enterprise sharing rates.

---

### Slide 13: Experimental Result 3: Preserving QA Answer Quality 
* **Spoken Script**:
  > "A common fear with document reordering is that changing the prompt will make the LLM give worse answers. We verified this across all 76,800 live completions using Exact Match, token F1, and neural semantic similarity using SentenceTransformers.
  > 
  > Look at the numbers on the left:
  > Baseline retrieval order (B3) gets an EM of 0.527 and an F1 of 0.673. 
  > Our relevance-anchored policy (**B6**) gets **0.551 EM and 0.694 F1**—actually slightly higher!
  > 
  > On the right, our 95% bootstrap confidence intervals cross zero, which proves that the performance gains come with **zero statistical quality penalty**. Pinning the top-2 documents right next to the question successfully prevents Lost-in-the-Middle degradation."
* **Key Takeaway**: B6 provides massive cache speedups with zero degradation in LLM answer accuracy.

---

### Slide 14: Key Research Insights and Lessons Learned
* **Spoken Script**:
  > "We also gained several unexpected research insights:
  > 
  > **Insight 1: Why B4 failed to beat B3.** 
  > We originally expected that sorting Public $\to$ Group $\to$ Private (B4) would automatically increase cache hits. But B4 was actually slightly *worse* than B3 in 33 out of 36 tests! Why? Because within the 'Public' category, it still sorted documents by relevance. Different questions still started with different documents. Since prefix caching breaks on the very first token difference, B4 rarely formed a shared prefix. You *must* have a canonical, frequency-based order like B5 and B6.
  > 
  > **Insight 2: The Workload Break-Even Point.** 
  > When sharing is 0%, B5 and B6 are slightly slower than B3 because of canonical reordering overhead. The break-even crossover happens between **25% and 50% sharing**, above which our policies dominate."
* **Key Takeaway**: Prefix caching requires identical starting sequences; broad-to-narrow sorting alone is insufficient without canonical alignment.

---

### Slide 15: Phase 3 Road Map: Toward the Final Report
* **Spoken Script**:
  > "For our upcoming Phase 3 final report, we are expanding this work in four areas:
  > 1. **Multi-Seed Robustness**: Analyzing 1,344 simulation runs across 5 random seeds to quantify how random document assignments affect variance.
  > 2. **User Scalability**: Evaluating cache thrashing as the user base grows to 50 and 100 users under fixed GPU memory.
  > 3. **Mitigating Insider Threats with $k$-Anonymity**: Preventing co-authorized colleagues from probing query timing by only promoting prefixes to shared cache after $k$ distinct users ask for them.
  > 4. **Camera-Ready Paper**: Finalizing our formal 8-page paper draft in official ACL conference LaTeX format."
* **Key Takeaway**: We have an actionable roadmap covering scalability, insider threat analysis, and publication-ready drafting.

---

### Slide 16: Conclusion & Summary
* **Spoken Script**:
  > "To conclude:
  > - We achieved **0 unauthorized probe hits**, completely eliminating the timing side channel across 1, 2, and 4 GiB caches.
  > - We cut first-token response latency by **57%**.
  > - We increased serving throughput by **1.8x**—from 8.6 to 15.5 requests per second—while maintaining top answer accuracy.
  > 
  > Multi-tenant RAG systems do not have to choose between privacy and performance."
* **Key Takeaway**: Access-aware caching provides both provable privacy and near-optimal GPU efficiency.

---

### Slide 17: Thank You & Q&A 
* **Spoken Script**:
  > "Thank you very much for your time. Our code and reproducible benchmark matrix are publicly available on GitHub. We’d be happy to take any questions!"
* **Key Takeaway**: Open the floor for discussion and Q&A.

---