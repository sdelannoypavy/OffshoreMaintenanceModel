# MSOM Readiness Plan — Decomposed LPs for Offshore Substation Maintenance

Nov 20, 2026 · @Someone

## Objective and diagnosis

The paper becomes MSOM-ready when it leads with the maintenance problem and its contract, delivers the design comparison promised in the introduction, benchmarks against standard maintenance policies, reports optimality gaps, and carries one positive theoretical result on policy quality. The LP hierarchy and column generation stay, but as the engine in the back, not the story in the front.

What the current draft has: a sound MDP model with a novel contractual feature (penalty-free quota, notification lead time), a tractable LP hierarchy with column generation, a toy D-MDP example showing the first-order LP can be arbitrarily bad, and simulations on 1–3 substations against one self-designed heuristic.

What an MSOM referee will flag first, in likely order:

1. The design-comparison question of Section 1.1 is never answered in Section 5.
2. The only benchmark is the authors’ own two-step heuristic; no corrective, periodic, threshold-CBM or opportunistic policy.
3. No optimality gap: the LP lower bounds are never reported, and the anticipative bound gives ratios of 2–3× (simplified) and 5–20× (full) that cannot be interpreted.
4. Section 5.3 is unfinished (one observation, starred cells, Figure 6 labels CFLP/JFLP vs. Table 6 CDLP/DLP).
5. Section 1.4 states the contribution in two sentences, with no insight; the multi-component maintenance literature is absent; a dozen bibliography entries are never cited.
6. Theory: inclusion chain (25) unproved, Propositions 2–4 are short relaxation arguments, Appendix C is a negative result on generic D-MDPs. No statement about when the policy is good.

The plan below is organized as six workstreams (A–F). Scope decisions have been taken and only one remains open, the scale of the numerical study (see “Open decision”). “Sequencing” gives the timeline.

## Workstream A: fix and bound the current results

Everything else depends on trusting the numbers, so this comes first. Target: 3 weeks.

| Item | What to do | Effort | Required? |
| --- | --- | --- | --- |
| A1 Finish the full model | Run every retained method on all 1000 scenarios for 1, 2, 3 substations. Drop DLP-2 and DLP (enum.) from the full-model table instead of starring them. Fix Figure 6 labels. | 1–2 weeks compute | Required |
| A2 Report LP lower bounds | Simplified model: report Z for DLP, DLP+cuts, DLP-2 next to simulated policy cost; the cost is exact there so Z is a valid bound. Full model: Z of the order-1 LP is not a bound (D1), so report instead the valid lower bound from the order-1 LP with the (1/M₀)-scaled separable cost of the proof sketch, and label Z as an estimate. | 2 days | Required |
| A3 Information-relaxation dual bound | Replace the anticipative bound by a penalized perfect-information bound (Brown, Smith & Sun 2010), using the DLP value as the penalty. Gives a tight gap on every scenario. | 1–2 weeks | Required |
| A4 Explain DLP-Q | Add the discussion Section 3.2 promises: why copying the quota into components beats a quota subsystem (8.58 vs 3.74 on two substations). Pair with D2 and run its ablation: the copy formulation with the DLP-Q cost 60 ℓ\_m(n\_m), to separate the effect of the tighter polytope from that of the cost. | 1 day writing, half a day compute | Required |
| A5 Discretization check | The full model uses Δ = 15 for start days and quota. Run Δ = 5 on one substation to show the loss is small, or state the restriction up front as a modeling choice. | 3 days | Required (either option) |
| A6 Horizon check | Already done for the simplified model (H = 6 vs 12: 0.1% cost, 4.6× time). Repeat on the full model, one substation. | 2 days | Nice to have |

Deliverable: Tables 5 and 6 with a lower-bound column and a gap column, Figure 6 corrected, and a short paragraph on the choice of decomposition.

## Workstream B: baselines from the maintenance literature

The two-step heuristic (2SB) is the only comparator and reads as a straw man. Add the standard ladder below, all tuned by simulation on the same 1000 scenarios. The opportunistic policy (B4) is the one that decides whether the paper has a headline. Target: 3–4 weeks, overlapping with A.

| Item | Policy | Tuning | Effort | Required? |
| --- | --- | --- | --- | --- |
| B1 Corrective | Repair at failure only; group what fails together. | None | 1 day | Required (the floor everyone expects) |
| B2 Periodic / age-based | Fixed replacement interval per component. | Interval per component by grid search | 2 days | Required |
| B3 Threshold CBM | Repair component m when nₘ ≥ θₘ, no grouping. This is 2SB step 1 alone. | θₘ by grid search | 1 day | Required |
| B4 Opportunistic two-threshold CBM | When any component of a substation reaches its repair threshold, also repair every component above a lower opportunistic threshold (Olde Keizer et al. 2016/2017; Ding & Tian 2012). Technician capacity resolved greedily. Quota declared greedily as in 2SB. | Both thresholds per component by grid or coordinate search | 1 week | Required |
| B5 Block replacement | All key components of a substation every X years, X by grid search. | X | 1 day | Nice to have |
| B8 Keep 2SB | Retain as the “practitioner’s decoupled approach” (Kingsman 2020; Mankowska et al. 2014), not as the main comparator. | Already done | 0 | Required |

Reporting: every baseline enters Tables 5 and 6 with mean, CVaR, grouping rate and time, and the gap to the lower bound from A2/A3. State for each how its parameters were tuned, so no referee can call it under-tuned.

## Workstream C: managerial experiments

This is the core of the resubmission: it delivers the Section 1.1 promise and gives the paper its insights. Each sweep is one-dimensional, run with the DLP (CG) policy and the best baseline from B, on 2 substations unless noted. Target: 5–6 weeks, after A1 is reliable.

| Item | Sweep | Question it answers | Effort | Required? |
| --- | --- | --- | --- | --- |
| C1 Design comparison | 4–6 designs: transformer redundancy (1 vs 2 spare), fan margin (2 vs 4 redundant), converter threshold (1670 vs 1660 of 1680), repair durations (−30%). Plot 20-year operating cost vs. capex as a frontier. | Which design pays for itself? (the TSO’s investment question) | 2 weeks | Required |
| C2 Workforce | R ∈ {0.5, 1, 1.5, 2} with S fixed. | Marginal value of a technician | 3 days | Required |
| C3 Contract terms | K₀ ∈ {0, 15, 30, 45, 60}; L ∈ {0, 15, 30}. | Value of a penalty-free day; cost of the notification lead time. Feeds the contracting discussion (E4). | 1 week | Required |
| C4 Regions and scale | S ∈ {1, 2, 3} with R fixed at 1 vs. R = S/3 · R₁. Current tables show no economies of scale (≈786, 800, 801 per substation) because R is fixed. | When does sharing a team pay? | 1 week | Required (data mostly exists) |
| C5 Show the policy | One simulated 20-year trajectory in the style of Figure 1b; quota usage by period of the year; histogram of group sizes; timing of repairs within the year. | What does the policy do? | 3 days | Required |
| C6 Value of coordination | Decompose DLP’s gain over B3/B4 into grouping within a substation vs. sharing technicians across substations (run DLP with S independent teams of size R/S). | Where does the saving come from? | 3 days | Nice to have |
| C7 Robustness | MTBF misspecified ±30%; seasonal degradation (winter ×1.3); H = 6 vs 12 on the full model. | Does the policy survive model error? | 1 week | Required, short section |
| C8 Scalability | S ∈ {4, 5, 6} with CG; wall time per design evaluation; can 20 designs be compared overnight? | Is it usable for C1 at RTE scale? | 1 week compute | Open: decision 4a or 4b |

Each sweep yields one figure and one or two sentences of insight; the insights become the Section 1.4 bullets and the abstract’s last sentence.

## Workstream D: theory

MSOM does not need a theory paper, but it needs the easy statements proved and one positive result about the policy. D1–D4 are cheap and close visible holes; D5 is the positive result and is checked at the gate. Runs in parallel with B and C.

| Item | Statement to prove | Why it matters | Effort | Required? |
| --- | --- | --- | --- | --- |
| D1 Cost approximation | (i) The first-order cost (16)–(17) overestimates the true penalty (sum ≥ max). (ii) The order-2 pair correction of Appendix D is a Bonferroni lower bound on the true penalty, so order 1 and order 2 sandwich it. (iii) Gap bounded by (number of simultaneously degraded components − 1) × 60 × max ℓ. | Tells the reader what Z is in the full model; justifies A2’s caveat. | 2 days | Required |
| D2 Decomposition choice | The local polytope with quota copies and constraint (19f) is contained in the projection of the quota-subsystem polytope of Appendix B. | Explains the DLP vs. DLP-Q gap of Table 6 as a modeling principle: shared state belongs in every subsystem that uses it. | 3 days | Required |
| D3 Hierarchy | Prove the inclusion chain (25) and the projection claim; state Z¹ ≤ Z² ≤ … for the simplified model where cost is exact. | Currently asserted. | 2 days | Required |
| D4 Structural lemmas on the contract | (i) Period cost is piecewise linear in κ with breakpoints at multiples of Δ. (ii) Optimal declaration puts quota on maintenance days first. (iii) The single-component problem has a threshold optimal policy. | Backs the rounding heuristic of Section 3.4, the 2SB and B3 baselines, and the C3 insights. | 1 week | Required; (iii) optional |
| D5 Policy guarantee | Regime: S homogeneous substations, R = rS, fixed horizon. Show that a “substation-exact + fluid technician constraint” policy is asymptotically optimal as S → ∞, by the argument of Brown & Zhang (2022) with K constant. Complement with the numerical gap between DLP and the substation-exact LP on a reduced substation (three components, no quota), where the latter is solvable. | The one positive result on policy quality that MSOM referees will expect. | 3–4 weeks | Required |
| D7 Separation of cuts | State how cuts (C) are separated (enumerate pairs? greedy?) and their number; a short complexity remark. | Currently absent from Section 4.3. | 1 day | Required |

A bound on the extra loss from using DLP+cuts in place of the substation-exact policy is out of scope; it is stated as an open question in the conclusion.

Proof sketches for D1–D5 and D7, with pitfalls and what to hand in: Addendum: proof sketches

## Workstream E: literature and positioning

The draft positions itself only against W-MDP/D-MDP LP work and routing heuristics. An MSOM referee will come from multi-component maintenance and will not find their field. References below are from memory and must be verified before use. Target: 1 week, done during A.

| Item | Strand | Entries to check and place | Where in the paper | Required? |
| --- | --- | --- | --- | --- |
| E1 Multi-component maintenance | Economic dependence, grouping, rolling-horizon grouping | Dekker, Wildeman & van der Duyn Schouten (1997); Wildeman, Dekker & Smit (1997); Nicolai & Dekker (2008); de Jonge & Scarf (2020, EJOR); Olde Keizer, Flapper & Teunter (2017, already in bib, uncited); Olde Keizer, Teunter & Veldman (2016) | New first paragraph of the literature review; frames the 18% grouping gain | Required |
| E2 Offshore wind O&M | Opportunistic maintenance, logistics | Ding & Tian (2012); Tian et al. (2011); Sarker & Faiz (2016); Shafiee (2015); Stålhane et al. (2016, 2019) | Literature review; motivates baseline B4 | Required |
| E3 Restless bandits and index policies | Shared repairmen | Glazebrook, Mitchell & Ansell (2005, EJOR); Whittle (1988, uncited); Brown & Smith (2020, uncited); Gast et al. (2023, uncited); Zhang & Frazier (2021) | Literature review; motivates D5 | Required |
| E4 Performance-based contracts | Penalty and availability contracts | Kim, Cohen & Netessine (2007, MS); Guajardo et al. (2012, MS); availability-contract literature | A short paragraph in the introduction and the discussion of C3. The quota is a contract term; this is the most distinctly MSOM angle. | Required |
| E5 Approximate LP | Value-function side | de Farias & Van Roy (2003, 2004); Adelman (2007); Guestrin, Koller, Parr & Venkataraman (2003) for factored MDPs and the local/marginal polytope | Section 3 and D6 | Required |
| E6 Electricity-sector scheduling | Generator/outage maintenance | Froger et al. (2016, EJOR review); ROADEF/EURO 2010 challenge (EDF outages) | One sentence in the introduction | Nice to have |
| E7 Multi-state series systems | Capacity as max of losses | Lisnianski & Levitin (2003) | One citation at Figure 4 | Nice to have |
| E8 Bibliography hygiene | Cite or remove | Barnhart et al. (now used in D7); Goel & Meisel; Kergosien et al.; Mayne et al. and Rawlings et al. (cite at the reoptimization policy as MPC, or drop); Wolsey | Section 3.3, references | Required |

Positioning sentence to aim for: a multi-component CBM problem with economic dependence through outages, a shared workforce, and a contractual penalty-free quota, solved by LP relaxations of the MDP with a combinatorial joint action.

## Workstream F: rewrite and restructure the manuscript

The rewrite starts once C1–C4 have numbers; the structure can be fixed now. Target: 3 weeks at the end.

Target structure for MSOM (about 30 pages main text):

1. Introduction: the problem, the contract, the design question, three insight bullets, contributions written out.
2. Literature: multi-component maintenance (E1–E2), index policies and LP relaxations (E3, E5), contracts (E4), one paragraph on combinatorial-action MDPs.
3. Model: Section 2 as is, tightened; Figure 4 and the quota dynamics kept.
4. Solution approach: one section. The exact LP, the component-wise decomposition, DLP, and a paragraph each on column generation, CDLP, and cuts. Pricing MILPs, Appendix B, order-2 LP, and Appendix C move to the online appendix.
5. Theory: D1–D4 and, if it holds, D5, as one section of propositions with proofs in the appendix.
6. Numerical study: setup, calibration from RTE expert data (emphasize this), bounds and gaps (A), baselines (B), policy behavior (C5).
7. Managerial insights: C1–C4, C6–C7, each with one figure.
8. Conclusion: what generalizes (the three properties already listed), limits (stationarity, one constraint type), open question from D5 if not proved.

Tasks:

- [ ] Rewrite Section 1.4 contributions as prose, led by insights, then method, then theory.
- [ ] Soften the abstract’s “fits neither” claim: by substation it is a D-MDP; the issue is tractability.
- [ ] Move Appendix A pricing MILPs, Appendix B, Appendix D–F to the online appendix.
- [ ] Replace Figure 6 and add the C-sweep figures.
- [ ] Fix typos (“exemple”, “such a limited”, “makes optimization”), unify method names (DLP/CDLP throughout).
- [ ] Add a notation table or trim Table 2 to what the main text uses.
- [ ] Write the RTE case paragraph: where the MTBFs come from, how the designs in C1 map to real options.
- [ ] State the order-k LP with marginalization to every (k−1)-subgroup (D3), and add the cut-separation paragraph (D7) to Section 4.3.

## Open decision: scale of the numerical study

One choice remains. It should be made after A5 and once the compute time of C1 is known; both options use Δ = 15.

| Option | What you get | Cost | Fit |
| --- | --- | --- | --- |
| 4a 1–3 substations as now + C8 scalability to 4–6 | Supports the “compare designs fast” claim. | 1–2 weeks compute | Default |
| 4b 1–3 substations only | Cleaner tables; the scalability claim becomes a remark. | 0 | Acceptable |
| 4c Full model with Δ = 5 everywhere | Closer to practice; CG pricing MILPs become heavier. | Unknown, possibly weeks | Only if A5 shows Δ = 15 loses more than \~5% |

Option 4c (Δ = 5 everywhere) is taken only if A5 shows that Δ = 15 loses more than about 5%.

## Sequencing, gates and a minimal viable version

&#91;embedded content: plan timeline · 6 workstreams, 1 gate, submission late Feb 2027\]

A and E run first because every later number depends on them; B and D1–D4 start as soon as the simulator is trusted; C starts once A1 is complete; D5(a) runs in parallel and the gate checks that its proof is complete; F starts only after C has numbers. About 14 weeks of elapsed time, more if the two compute-heavy items (A1, C1) share one machine.

Scope: A1–A6; B1–B5, B8; C1–C7, plus C8 if the open decision goes to 4a; D1–D5, D7; E1–E8; F. About 12 weeks of elapsed time, more if A1 and C1 share one machine.

If time runs short, the first items to cut are C8, A6, B5 and C6, in that order.

Owners and dates are left blank on purpose; fill the tables above once the team has met.
