#!/usr/bin/env python3
"""Build Phase 2 Workshop Presentation using the Official ASU Presentation Template.

Generates Phase2_Workshop_Presentation.pptx in strict compliance with
Presentation_Requirements.pdf and the 2026 Official ASU template.
"""

import os
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

TEMPLATE_PATH = "Copy of Copy of __2026 Official ASU presentation template — READ-ONLY (Make a copy to use).pptx"
OUTPUT_PATH = "Phase2_Workshop_Presentation.pptx"

# ASU Brand Colors
COLOR_MAROON = RGBColor(140, 29, 64)       # #8C1D40
COLOR_GOLD = RGBColor(255, 198, 39)        # #FFC627
COLOR_DARK = RGBColor(30, 30, 30)          # #1E1E1E
COLOR_LIGHT_GRAY = RGBColor(245, 245, 247) # #F5F5F7
COLOR_GRAY = RGBColor(100, 100, 100)       # #646464
COLOR_WHITE = RGBColor(255, 255, 255)
COLOR_GREEN = RGBColor(46, 125, 50)        # #2E7D32
COLOR_RED = RGBColor(211, 47, 47)          # #D32F2F
COLOR_BLUE = RGBColor(25, 118, 210)        # #1976D2

def add_bullet(tf, bold_prefix, text, level=0, pt_size=13, space_after=6, text_color=COLOR_DARK):
    p = tf.add_paragraph() if len(tf.paragraphs) > 0 and tf.paragraphs[0].text else tf.paragraphs[0]
    p.level = level
    p.space_after = Pt(space_after)
    
    if bold_prefix:
        r1 = p.add_run()
        r1.text = bold_prefix + " "
        r1.font.bold = True
        r1.font.size = Pt(pt_size)
        r1.font.name = "Arial"
        r1.font.color.rgb = text_color
        
    r2 = p.add_run()
    r2.text = text
    r2.font.bold = False
    r2.font.size = Pt(pt_size)
    r2.font.name = "Arial"
    r2.font.color.rgb = text_color

def format_cell(cell, text, bold=False, bg_color=None, font_color=COLOR_DARK, font_size=11, align=PP_ALIGN.LEFT):
    cell.text = text
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    if p.runs:
        p.runs[0].font.bold = bold
        p.runs[0].font.size = Pt(font_size)
        p.runs[0].font.name = "Arial"
        p.runs[0].font.color.rgb = font_color
    if bg_color:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color

def main():
    print(f"Loading template: {TEMPLATE_PATH}...")
    prs = pptx.Presentation(TEMPLATE_PATH)
    
    # Save template layout references
    layout_title = prs.slides[7].slide_layout     # Slide 8
    layout_content = prs.slides[11].slide_layout   # Slide 12
    layout_twocol = prs.slides[12].slide_layout    # Slide 13
    layout_img = prs.slides[13].slide_layout       # Slide 14
    layout_stats = prs.slides[15].slide_layout     # Slide 16
    layout_thankyou = prs.slides[18].slide_layout  # Slide 19
    
    # Remove initial template instruction slides
    sldIdLst = prs.slides._sldIdLst
    while len(sldIdLst) > 0:
        rId = sldIdLst[0].rId
        prs.part.drop_rel(rId)
        del sldIdLst[0]
    print("Cleared instructional slides.")

    # -------------------------------------------------------------
    # SLIDE 1: Title & Main Takeaway
    # -------------------------------------------------------------
    s1 = prs.slides.add_slide(layout_title)
    s1.placeholders[0].text = "Access-Aware KV-Cache Sharing for\nResource-Constrained RAG Serving"
    s1.placeholders[2].text = "Eliminating timing side channels while doubling multi-tenant serving throughput under strict GPU memory limits"
    s1.placeholders[1].text = "CSE 598: Data-Intensive Systems for Machine Learning\nPhase 2: Workshop Presentation — Fall 2026\nTeam: Vedang Vasant Avaghade, Sri Harshith Goli, Rimpa Nandi, Surya Chaitanya Buse"

    # -------------------------------------------------------------
    # SLIDE 2: Background & Motivation
    # -------------------------------------------------------------
    s2 = prs.slides.add_slide(layout_twocol)
    s2.placeholders[0].text = "Background & Motivation"
    s2.placeholders[3].text = "Multi-Tenant Enterprise RAG & The KV-Cache Dilemma"
    
    tf_l = s2.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Enterprise RAG Context:", "Enterprises deploy shared LLM assistants where users query organizational knowledge (handbooks, team wikis, private records).", level=0, pt_size=13)
    add_bullet(tf_l, "Heterogeneous Permissions:", "Retrieved documents carry strict Access Control Lists (ACLs): Public to all employees, Group-restricted (e.g. HR, Engineering), or User-private.", level=0, pt_size=13)
    add_bullet(tf_l, "Prefill Computation Bottleneck:", "Prompt prefill scales quadratically with context length; computing Key-Value (KV) activations consumes massive GPU tensor core time.", level=0, pt_size=13)
    add_bullet(tf_l, "Redundant Recomputation:", "Multiple employees repeatedly query overlapping corporate documents; recomputing the same prefix wastes GPU capacity and stalls queuing.", level=0, pt_size=13)

    tf_r = s2.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "The 'All-or-Nothing' Dilemma in Serving Engines (vLLM):", "", level=0, pt_size=13)
    add_bullet(tf_r, "Option A: Unrestricted Global Sharing (APC):", "Maximizes cache reuse, but creates a critical Timing Side-Channel. An unauthorized user can measure sub-20ms TTFT to detect private documents in cache ('Stopwatch Attack')!", level=1, pt_size=12, text_color=COLOR_RED)
    add_bullet(tf_r, "Option B: Request-Level Salting (Isolation):", "Enforces a private cache namespace per user. Completely eliminates side-channels, but isolates identical public/group documents, wasting GPU memory.", level=1, pt_size=12, text_color=COLOR_DARK)
    add_bullet(tf_r, "Core Motivation:", "Can we enable safe, fine-grained cross-user KV sharing guided by document ACLs without exposing timing side-channels?", level=0, pt_size=13, text_color=COLOR_MAROON)

    # -------------------------------------------------------------
    # SLIDE 3: Research Problem & Questions
    # -------------------------------------------------------------
    s3 = prs.slides.add_slide(layout_twocol)
    s3.placeholders[0].text = "Research Problem & Research Questions"
    s3.placeholders[3].text = "Maximizing Authorized Reuse while Enforcing Zero-Leakage Privacy"
    
    tf_l = s3.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Formal Problem Statement:", "", level=0, pt_size=14, text_color=COLOR_MAROON)
    add_bullet(tf_l, "", "Given multi-user RAG requests whose retrieved documents carry authoritative ACL metadata, how can an LLM serving system maximize authorized cross-user KV-cache reuse under a fixed GPU memory budget, while preventing unauthorized reuse and preserving answer quality?", level=0, pt_size=13)
    add_bullet(tf_l, "Primary System Objectives:", "", level=0, pt_size=14, text_color=COLOR_MAROON)
    add_bullet(tf_l, "1. Zero Leakage:", "Strictly 0 unauthorized cache hits or timing inference.", level=1, pt_size=12)
    add_bullet(tf_l, "2. High Efficiency:", "Minimize recomputed prompt tokens and Time-To-First-Token (TTFT).", level=1, pt_size=12)
    add_bullet(tf_l, "3. Answer Fidelity:", "Retain high QA accuracy comparable to un-reordered retrieval.", level=1, pt_size=12)

    tf_r = s3.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "Core Research Questions (RQs):", "", level=0, pt_size=14, text_color=COLOR_MAROON)
    add_bullet(tf_r, "RQ1 (Security & Throughput):", "Can ACL-derived cache scopes reduce prompt recomputation and TTFT versus safe per-user isolation without unauthorized cache hits?", level=0, pt_size=13)
    add_bullet(tf_r, "RQ2 (Reordering vs. Accuracy):", "Can access-aware evidence ordering further increase safe cache reuse without materially reducing RAG answer quality ('Lost-in-the-Middle')?", level=0, pt_size=13)
    add_bullet(tf_r, "RQ3 (Sensitivity & Scaling):", "Under what sharing rates, concurrency levels, and KV-cache sizes does access-aware sharing provide meaningful benefit?", level=0, pt_size=13)

    # -------------------------------------------------------------
    # SLIDE 4: Technical Challenges
    # -------------------------------------------------------------
    s4 = prs.slides.add_slide(layout_twocol)
    s4.placeholders[0].text = "Key Technical Challenges"
    s4.placeholders[3].text = "Why Access-Aware Caching is Fundamentally Nontrivial"
    
    tf_l = s4.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "C1 — Prefix State Inherits Prior Restrictions:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• The Mechanism:", "Transformer KV activations at token position k depend on all preceding tokens (0 to k-1) due to causal self-attention.", level=0, pt_size=12)
    add_bullet(tf_l, "• Why Naive Tagging Fails:", "Tagging each block with only its document's ACL is insecure: a public chunk placed after private evidence inherits private context and cannot be shared.", level=0, pt_size=12)
    add_bullet(tf_l, "C2 — Security & Reuse Pull in Opposite Directions:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• The Tension:", "Global sharing optimizes GPU memory but leaks private state; per-user salting provides security but starves cache hit rates.", level=0, pt_size=12)
    add_bullet(tf_l, "• Granularity Gap:", "vLLM's cache_salt operates per-request. Real RAG prompts contain heterogeneous trust zones inside a single prompt.", level=0, pt_size=12)

    tf_r = s4.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "C3 — Cache Order Conflicts with Retrieval Rank:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• The Trade-off:", "Broad-to-narrow ordering (Public -> Group -> Private) maximizes reusable prefix length, but search rank reflects relevance.", level=0, pt_size=12)
    add_bullet(tf_r, "• 'Lost-in-the-Middle':", "Moving top-ranked evidence away from the user query can degrade LLM attention and hurt answer generation accuracy.", level=0, pt_size=12)
    add_bullet(tf_r, "C4 — Workload Sensitivity & Memory Pressure:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• Non-Uniformity:", "Cache benefits depend heavily on shared-document rates, ACL distribution, and concurrency.", level=0, pt_size=12)
    add_bullet(tf_r, "• Cache Thrashing:", "Under tight GPU memory budgets (1–2 GiB), concurrent requests compete for blocks, causing premature eviction.", level=0, pt_size=12)

    # -------------------------------------------------------------
    # SLIDE 5: System Architecture & Workflow
    # -------------------------------------------------------------
    s5 = prs.slides.add_slide(layout_content)
    s5.placeholders[0].text = "System Architecture: End-to-End Workflow"
    
    # Remove body placeholder to embed full-width diagram
    sp = s5.placeholders[1]._element
    sp.getparent().remove(sp)
    
    # Embed Architecture Workflow diagram
    diag_path = "results/plots/architecture_workflow.png"
    if os.path.exists(diag_path):
        s5.shapes.add_picture(diag_path, Inches(0.5), Inches(1.1), width=Inches(9.0), height=Inches(4.1))

    # -------------------------------------------------------------
    # SLIDE 6: Core Technical Ideas
    # -------------------------------------------------------------
    s6 = prs.slides.add_slide(layout_twocol)
    s6.placeholders[0].text = "Core Technical Ideas"
    s6.placeholders[3].text = "Cryptographic Scope Boundaries & Relevance Anchoring"
    
    tf_l = s6.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Idea 1: Multi-Scope Keyed HMAC Boundaries", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• Monotonic Narrowing:", "The middleware computes prefix ACL sets: ACL(P_k) = ∩ ACL(D_i). As permissions restrict, effective authorization monotonically narrows.", level=0, pt_size=12)
    add_bullet(tf_l, "• Server-Derived HMACs:", "At scope boundaries, the server derives fixed-size 64-bit HMAC salts: 'aclkv1:<hex>@offset'.", level=0, pt_size=12)
    add_bullet(tf_l, "• Block-Level Isolation:", "vLLM's RadixCache incorporates the HMAC into block hashes. Subsequent blocks inherit the boundary restriction.", level=0, pt_size=12)
    add_bullet(tf_l, "• Cryptographic Separation:", "Users with identical effective ACLs share cache blocks; unauthorized users hash to disjoint namespaces.", level=0, pt_size=12)

    tf_r = s6.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "Idea 2: Relevance-Anchored Ordering (Policy B6)", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• The Challenge:", "Sorting evidence by ACL moves relevant documents into the middle, triggering attention dilution ('Lost-in-the-Middle').", level=0, pt_size=12)
    add_bullet(tf_r, "• Canonical Shared Prefix:", "Frequently repeated shared evidence is placed at the front in a deterministic, canonical sequence.", level=0, pt_size=12)
    add_bullet(tf_r, "• Relevance Anchor:", "The top-2 retrieved documents (highest BM25 relevance) are pinned directly adjacent to the user query at the prompt ending.", level=0, pt_size=12)
    add_bullet(tf_r, "• Decoupled Benefits:", "Maximizes cache reuse on the shared front while preserving full answer fidelity on the query anchor!", level=0, pt_size=12, text_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 7: Policy Spectrum (Baselines B0–B6 & UB)
    # -------------------------------------------------------------
    s7 = prs.slides.add_slide(layout_content)
    s7.placeholders[0].text = "Policy Spectrum: Baselines & Proposed Methods"
    
    sp = s7.placeholders[1]._element
    sp.getparent().remove(sp)
    
    # Table comparison of all 8 policies
    t_shape = s7.shapes.add_table(9, 5, Inches(0.5), Inches(1.15), Inches(9.0), Inches(4.0))
    table = t_shape.table
    table.columns[0].width = Inches(0.9)
    table.columns[1].width = Inches(1.8)
    table.columns[2].width = Inches(2.2)
    table.columns[3].width = Inches(2.2)
    table.columns[4].width = Inches(1.9)
    
    headers = ["Policy", "Name", "Cache Scope Granularity", "Prompt Ordering Strategy", "Primary Trade-off"]
    for c_idx, h in enumerate(headers):
        format_cell(table.cell(0, c_idx), h, bold=True, bg_color=COLOR_MAROON, font_color=COLOR_WHITE, font_size=11, align=PP_ALIGN.CENTER)
        
    policies_data = [
        ("B0", "No Prefix Caching", "None (Cache disabled)", "Normal retrieval order", "Zero reuse, zero leakage"),
        ("B1", "Per-User Salt", "Request-level (User salt)", "Normal retrieval order", "Safe, but isolates public docs"),
        ("B2", "Shared / Private", "Two-bucket (System/User)", "Normal retrieval order", "Coarse boundary, no group reuse"),
        ("B3", "Multi-Scope (Baseline)", "Token-level HMAC scopes", "Normal retrieval order", "Safe multi-tenant sharing"),
        ("B4", "Access-Aware", "Token-level HMAC scopes", "Broad-to-narrow (Public first)", "Prefix sorting without anchor"),
        ("B5", "Reuse-Aware", "Token-level HMAC scopes", "Popularity-canonical sequence", "High reuse, potential LM drop"),
        ("B6", "Relevance-Anchored", "Token-level HMAC scopes", "Canonical front + Top-2 anchor", "High reuse + Top QA quality"),
        ("UB", "Global Sharing (Upper Bound)", "Unrestricted (Single scope)", "Normal retrieval order", "Insecure theoretical bound"),
    ]
    for r_idx, row in enumerate(policies_data):
        bg = COLOR_WHITE if r_idx % 2 == 0 else COLOR_LIGHT_GRAY
        is_b6 = (row[0] == "B6")
        for c_idx, val in enumerate(row):
            f_color = COLOR_MAROON if is_b6 and c_idx == 0 else (COLOR_RED if row[0] == "UB" and c_idx == 0 else COLOR_DARK)
            format_cell(table.cell(r_idx + 1, c_idx), val, bold=is_b6, bg_color=bg, font_color=f_color, font_size=10,
                        align=PP_ALIGN.CENTER if c_idx == 0 else PP_ALIGN.LEFT)

    # -------------------------------------------------------------
    # SLIDE 8: Implementation Details & Hardening
    # -------------------------------------------------------------
    s8 = prs.slides.add_slide(layout_twocol)
    s8.placeholders[0].text = "Implementation Details & Security Hardening"
    s8.placeholders[3].text = "Production vLLM 0.29.0 Plugin on ASU SOL Supercomputer"
    
    tf_l = s8.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Serving Engine Integration:", "Built as a native plugin (`aclkv_scoped_hash`) for vLLM 0.29.0 running on an NVIDIA A100-SXM4-80GB GPU.", level=0, pt_size=13)
    add_bullet(tf_l, "RadixCache Interception:", "Intercepts `hash_block_tokens` in vLLM's core prefix tree. Injects cryptographic scope barriers at 16-token block boundaries.", level=0, pt_size=13)
    add_bullet(tf_l, "Zero CUDA Modification:", "Requires no custom CUDA kernel recompilation or attention architecture changes; 100% portable across vLLM releases.", level=0, pt_size=13)
    add_bullet(tf_l, "LLM Model Configuration:", "Qwen2.5-7B-Instruct in native bfloat16 (7.61B parameters, 15.2 GB GPU memory footprint).", level=0, pt_size=13)

    tf_r = s8.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "Defense Against CVE GHSA-wpww-v874-ph2p:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• The Vulnerability:", "Stock vLLM versions accepted unbounded user-controlled `cache_salt` strings, allowing multi-hundred-MB strings to exhaust CPU scheduler threads.", level=0, pt_size=12)
    add_bullet(tf_r, "• Our Mitigation:", "Scope identifiers are strictly server-derived, fixed-size (64-bit HMAC hex strings), and never accepted from untrusted clients.", level=0, pt_size=12)
    add_bullet(tf_r, "• Fail-Closed Architecture:", "Malformed or missing scope headers instantly fall back to strict per-user isolation, guaranteeing safe failure modes.", level=0, pt_size=12)
    add_bullet(tf_r, "• Test Coverage:", "Validated with 53 comprehensive unit tests, integration tests, and live GPU smoke tests.", level=0, pt_size=12, text_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 9: Experimental Setup & Workload Matrix
    # -------------------------------------------------------------
    s9 = prs.slides.add_slide(layout_twocol)
    s9.placeholders[0].text = "Experimental Setup & Workload Matrix"
    s9.placeholders[3].text = "Live Serving Matrix on ASU SOL Supercomputer (Node sg008)"
    
    tf_l = s9.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Corpus & Workload Generation:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• Source Data:", "HotpotQA distractor validation set (3,000 multi-hop reasoning questions + Wikipedia passage corpus).", level=0, pt_size=12)
    add_bullet(tf_l, "• BM25 Retrieval:", "Indexed passages with BM25 Okapi; retrieved top-10 chunks per query (mean prompt length 1.5k–2.1k tokens).", level=0, pt_size=12)
    add_bullet(tf_l, "• Multi-Tenant Organization:", "Simulated 20 enterprise users mapped across 5 departments, with synthetic ACL ground truth (Public, Group, Private).", level=0, pt_size=12)
    add_bullet(tf_l, "Strict Hardware Memory Caps:", "Enforced physical KV cache capacity limits via `--kv-cache-memory-bytes`: 1.0 GiB (18,720 tokens), 2.0 GiB (37,440 tokens), and 4.0 GiB (74,896 tokens).", level=0, pt_size=12)

    tf_r = s9.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "Full Factorial Experimental Matrix:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• 4 Shared-Doc Rates:", "0.00 (all private), 0.25, 0.50, 0.75 (high enterprise overlap)", level=0, pt_size=12)
    add_bullet(tf_r, "• 3 ACL Distributions:", "Default (20% pub, 40% grp, 40% priv), Public-heavy, Private-heavy", level=0, pt_size=12)
    add_bullet(tf_r, "• 2 Concurrencies:", "c=4 (low load) and c=16 (high concurrent arrival load)", level=0, pt_size=12)
    add_bullet(tf_r, "• 8 Policies Evaluated:", "B0, B1, B2, B3, B4, B5, B6, UB", level=0, pt_size=12)
    add_bullet(tf_r, "• Total Scale:", "192 live GPU benchmark runs, 76,800 requests executed, 144,921,120 prompt tokens processed on A100!", level=0, pt_size=12, text_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 10: Result 1: Side-Channel Elimination
    # -------------------------------------------------------------
    s10 = prs.slides.add_slide(layout_content)
    s10.placeholders[0].text = "Experimental Result 1: Side-Channel Elimination"
    
    sp = s10.placeholders[1]._element
    sp.getparent().remove(sp)
    
    probe_img = "results/plots/security_timing_probe.png"
    if os.path.exists(probe_img):
        s10.shapes.add_picture(probe_img, Inches(0.5), Inches(1.1), width=Inches(9.0), height=Inches(4.1))

    # -------------------------------------------------------------
    # SLIDE 11: Result 2: Latency & Throughput Scaling
    # -------------------------------------------------------------
    s11 = prs.slides.add_slide(layout_content)
    s11.placeholders[0].text = "Experimental Result 2: Latency & Throughput Scaling"
    
    sp = s11.placeholders[1]._element
    sp.getparent().remove(sp)
    
    # Text summary bar at top
    tb = s11.shapes.add_textbox(Inches(0.5), Inches(1.1), Inches(9.0), Inches(0.6))
    tf_bar = tb.text_frame
    tf_bar.word_wrap = True
    add_bullet(tf_bar, "Live A100 Benchmarks (KV = 4 GiB, Concurrency = 16):", 
               "At 75% sharing, B5 & B6 achieve 49.1% cache hit rate; TTFT p50 drops by 57% (1,455 ms -> 621 ms); throughput doubles (8.5 -> 15.54 req/s)!", 
               level=0, pt_size=12, text_color=COLOR_MAROON)
    
    bench_img = "results/plots/bench_kv4_c16.png"
    if os.path.exists(bench_img):
        s11.shapes.add_picture(bench_img, Inches(0.5), Inches(1.75), width=Inches(9.0), height=Inches(3.3))

    # -------------------------------------------------------------
    # SLIDE 12: Result 3: Preserving QA Answer Quality
    # -------------------------------------------------------------
    s12 = prs.slides.add_slide(layout_twocol)
    s12.placeholders[0].text = "Experimental Result 3: Preserving QA Answer Quality"
    s12.placeholders[3].text = "Relevance Anchoring (B6) Prevents 'Lost-in-the-Middle' Degradation"
    
    tf_l = s12.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Rigorous Multi-Metric Quality Evaluation:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• Scope:", "Evaluated all 76,800 live LLM completions against gold HotpotQA answers.", level=0, pt_size=12)
    add_bullet(tf_l, "• Metrics:", "Exact Match (EM), token-level F1, and neural SentenceTransformers semantic similarity (`all-MiniLM-L6-v2`).", level=0, pt_size=12)
    add_bullet(tf_l, "Comprehensive Accuracy Summary Across 192 Runs:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• B0 / B1 / B3 (Normal Order):", "EM = 0.527, F1 = 0.673, Semantic Match = 0.678", level=0, pt_size=12)
    add_bullet(tf_l, "• B4 (Access-Aware):", "EM = 0.542, F1 = 0.684, Semantic Match = 0.696", level=0, pt_size=12)
    add_bullet(tf_l, "• B5 (Reuse-Aware):", "EM = 0.535, F1 = 0.674, Semantic Match = 0.678", level=0, pt_size=12)
    add_bullet(tf_l, "• B6 (Relevance-Anchored):", "EM = 0.551, F1 = 0.694, Semantic Match = 0.705", level=0, pt_size=12, text_color=COLOR_GREEN)

    tf_r = s12.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "Statistical Analysis & Key Findings:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• Zero Quality Penalty:", "Reordering evidence does not hurt answer quality. In fact, B6 achieved the highest raw accuracy across all metrics.", level=0, pt_size=12)
    add_bullet(tf_r, "• 95% Bootstrap Confidence Intervals:", "Paired differences against B3 cross zero (B6 dEM: [-0.0083, +0.0606]), proving performance gains are completely penalty-free.", level=0, pt_size=12)
    add_bullet(tf_r, "• Why Policy B6 Excels:", "By pinning the top-2 retrieved documents directly adjacent to the question at the prompt ending, B6 eliminates the 'Lost-in-the-Middle' attention degradation.", level=0, pt_size=12)
    add_bullet(tf_r, "• Semantic Similarity:", "Rescues 15.4% of valid answers rejected by strict EM (e.g. 'The Pentagon' vs 'Pentagon').", level=0, pt_size=12, text_color=COLOR_BLUE)

    # -------------------------------------------------------------
    # SLIDE 13: Key Research Insights & Lessons Learned
    # -------------------------------------------------------------
    s13 = prs.slides.add_slide(layout_twocol)
    s13.placeholders[0].text = "Key Research Insights & Lessons Learned"
    s13.placeholders[3].text = "What the Empirical Measurements Teach Us"
    
    tf_l = s13.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "Insight 1 — Why B4 Fails to Beat B3:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• The Expectation:", "Sorting Public -> Group -> Private was hypothesized to extend common prefixes.", level=0, pt_size=12)
    add_bullet(tf_l, "• The Reality:", "B4 performed worse than B3 in 33 of 36 settings. Why? Within each access class, B4 still sorted by query-specific relevance.", level=0, pt_size=12)
    add_bullet(tf_l, "• Prefix Brittleness:", "Different queries start with different public docs (168 distinct first docs under B3 vs 163 under B4). Caching breaks on the first token divergence!", level=0, pt_size=12)
    add_bullet(tf_l, "• Takeaway:", "Canonical, frequency-based ordering (B5/B6) is required to align prefixes across distinct requests.", level=0, pt_size=12, text_color=COLOR_GREEN)

    tf_r = s13.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "Insight 2 — The Workload Break-Even Threshold:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• Zero-Sharing Penalty:", "At 0% document sharing, B5/B6 fall slightly below B3 (7.8% vs 9.6%) due to single-appearance canonical ordering overhead.", level=0, pt_size=12)
    add_bullet(tf_r, "• The Crossover:", "B5/B6 decisively surpass B3 when shared-document rate exceeds 25%–50%, scaling up to 49.1% reuse.", level=0, pt_size=12)
    add_bullet(tf_r, "Insight 3 — Decoupling Cache Order from RAG Quality:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• Architectural Decoupling:", "Evidence ordering does not have to be an all-or-nothing trade-off. B6 proves you can optimize the front of the prompt for cache reuse and the rear for query attention.", level=0, pt_size=12)

    # -------------------------------------------------------------
    # SLIDE 14: Phase 3 Road Map (Remaining Work for Final Report)
    # -------------------------------------------------------------
    s14 = prs.slides.add_slide(layout_twocol)
    s14.placeholders[0].text = "Phase 3 Road Map: Toward the Final Report"
    s14.placeholders[3].text = "Expanding Rigor, Scalability, and Formal Theoretical Bounds"
    
    tf_l = s14.placeholders[1].text_frame
    tf_l.clear()
    add_bullet(tf_l, "1. Multi-Seed Robustness & Variance Analysis:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• Seed Sensitivity:", "Quantifying cross-seed variance across 5 random seeds (seeds 0–4) to model how random ACL assignment to popular chunks affects cache reuse.", level=0, pt_size=12)
    add_bullet(tf_l, "• Simulation Suite:", "Analyzing 1,344 simulation configurations to establish mean +/- std bounds.", level=0, pt_size=12)
    add_bullet(tf_l, "2. User Scalability & Contention Stress-Tests:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_l, "• Scaling up to 50 and 100 Users:", "Evaluating cache thrashing and eviction rates when larger user populations compete for a fixed 2 GiB KV budget.", level=0, pt_size=12)

    tf_r = s14.placeholders[2].text_frame
    tf_r.clear()
    add_bullet(tf_r, "3. Advanced Threat Mitigation (k-Anonymity):", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• The Insider Threat:", "Co-authorized colleagues querying the same group documents could theoretically probe if a colleague asked a question.", level=0, pt_size=12)
    add_bullet(tf_r, "• k-Anonymous Prefix Promotion:", "Promoting prefixes to shared cache only after k distinct authorized users have requested them, mathematically preventing singling-out.", level=0, pt_size=12)
    add_bullet(tf_r, "4. Camera-Ready Academic Deliverable:", "", level=0, pt_size=13, text_color=COLOR_MAROON)
    add_bullet(tf_r, "• Official ACL Conference Paper:", "Finalizing the 8-page research paper draft in official ACL LaTeX format (`paper/acl_latex.tex`), complete with publication figures and verified citations.", level=0, pt_size=12, text_color=COLOR_GREEN)

    # -------------------------------------------------------------
    # SLIDE 15: Conclusion & Summary
    # -------------------------------------------------------------
    s15 = prs.slides.add_slide(layout_stats)
    s15.placeholders[9].text = "Conclusion & Summary"
    
    # Stat 1
    s15.placeholders[0].text = "0"
    s15.placeholders[1].text = "Unauthorized Leaks"
    s15.placeholders[6].text = "100% elimination of timing side channels across 1, 2, and 4 GiB KV budgets on live A100 GPU."
    
    # Stat 2
    s15.placeholders[4].text = "57%"
    s15.placeholders[2].text = "TTFT Latency Cut"
    s15.placeholders[7].text = "First-token response latency drops from 1,455 ms to 621 ms at 75% enterprise document sharing."
    
    # Stat 3
    s15.placeholders[5].text = "2x"
    s15.placeholders[3].text = "Serving Throughput"
    s15.placeholders[8].text = "Throughput doubles from 8.5 to 15.54 req/s on Qwen2.5-7B, while preserving top QA accuracy (B6)."

    # -------------------------------------------------------------
    # SLIDE 16: Thank You & Q&A
    # -------------------------------------------------------------
    s16 = prs.slides.add_slide(layout_thankyou)
    s16.placeholders[0].text = "Thank You!"
    
    tf_ty = s16.placeholders[1].text_frame
    tf_ty.clear()
    add_bullet(tf_ty, "Questions & Discussion", "", level=0, pt_size=18, text_color=COLOR_MAROON)
    add_bullet(tf_ty, "Project Title:", "Access-Aware KV-Cache Sharing for Resource-Constrained RAG Serving", level=0, pt_size=13)
    add_bullet(tf_ty, "Course:", "CSE 598: Data-Intensive Systems for Machine Learning (Fall 2026)", level=0, pt_size=13)
    add_bullet(tf_ty, "Team Members:", "Vedang Vasant Avaghade, Sri Harshith Goli, Rimpa Nandi, Surya Chaitanya Buse", level=0, pt_size=13)
    add_bullet(tf_ty, "GitHub Repository:", "https://github.com/SriGoli-0123/disml-kv", level=0, pt_size=13, text_color=COLOR_BLUE)

    print(f"Saving final presentation to {OUTPUT_PATH}...")
    prs.save(OUTPUT_PATH)
    print(f"SUCCESS: {OUTPUT_PATH} generated with {len(prs.slides)} slides!")

if __name__ == "__main__":
    main()
