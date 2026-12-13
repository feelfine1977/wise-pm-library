# Evaluation: WISE on the BPI Challenge 2019 log

This document summarises the evaluation of WISE on the BPI Challenge 2019 purchase-to-pay log. The [evaluation notebook](notebooks/WISE_BPIC19_Evaluation_Story.ipynb) reproduces both passes, Figures 4–9 and the numerical checks. The [extended notebook](notebooks/WISE_BPIC19_Extended_Story.ipynb) follows each finding to individual items.

Scores throughout the calculation are deviation scores: larger values mean greater assessed deviation. The Priority Index uses the positive excess of the slice mean over its comparison reference. A higher-is-better display can optionally show one minus the score; it is not used in the calculation.

The log has 1,595,923 events for 251,734 purchase order items in 76,349 purchasing documents. The case is the purchase order item. Every item follows one of four flow types: DF1 (3-way match, invoice after goods receipt), DF2 (3-way match, invoice before goods receipt allowed), 2-way match, and consignment. "Receipt" stands for a goods receipt or a service entry sheet.

## What is evaluated

The company behind the log asks, in the third question of the challenge: *"Which Purchase Documents stand out from the log? Where are deviations from the processes [...] and how severe are these deviations? Deviations may be according to the prescribed high-level process flow, but also with respect to the values of the invoices. Which customers produce a lot of rework as invoices are wrong, etc.?"* The process owner's concern is compliance, defined as: *"the amounts of the line item, the goods receipt messages (if applicable) and the invoices have to match"*.

| Part | The company asks | WISE output that answers it |
|---|---|---|
| Q3a | which purchasing documents stand out | Priority Index per purchasing document, one prioritised list per view |
| Q3b | where the deviations are | Priority Index per slice (spend area and flow type) and per layer; drill-down to vendor |
| Q3c | how severe they are | deviation scores between 0 and 1; rate of deviating cases in a slice against all other cases |
| Q3d | in the process flow, and in the invoice values | separate layers for flow and for values |
| Q3e | who produces rework | a rework layer; Priority Index per vendor |

Answering this question is the task. The evaluation asks whether WISE does the task well:

| ID | Evaluation question | It fails if | Result |
|---|---|---|---|
| EQ1 | Can the owner's stated requirements be written as a WISE norm? | a requirement cannot be expressed, or needs data the log does not have | Nine of the twelve constraints use types from the catalogue. A4 and A5 need an order comparison and B3 a one-sided balance. The refined norm adds T1, C3 and C4 |
| EQ2 | Do the leading priorities reflect deviations from the norm? | a priority only reflects size, missing data or an artefact | Higher rates in the leading slices show that size alone cannot explain their priority. The same slice leads each view at 60, 90 and 120 days |
| EQ3 | Can a priority be traced back to a constraint, to cases and to the recorded events? | the explanation does not match the records | Figure 7 follows Logistics DF1 from the Compliance ranking through Flow and A2 to two item histories. Reviewing the events also led to the restriction of A5 |
| EQ4 | Do different views lead to different priorities? | every view gives the same list | Weights on one combined score did not separate the perspectives, in step 1 and in step 2. One Priority Index per layer and the two combined views do |
| EQ5 | Are the priorities stable when assessment settings are changed within reason? | the order flips under small changes | Value and Rework retain all five positive-priority slices; Flow and Compliance retain at least four. Timeliness retains Packaging first; lower priorities depend on the scale |

## Two passes through WISE

The first pass uses the challenge requirements (Step 1 below). The second pass refines the norm (Step 2) and ranks the slices under six views (Step 3).

| Step | What is done | What the assessment shows | Why the next step follows |
|---|---|---|---|
| 1. A norm from the owner's words | Twelve constraints are taken sentence by sentence from the challenge description, in three layers: Flow, Value, Invoice rework. All 251,734 cases are scored. | Logistics DF1 has the highest Priority Index in every view. Under equal layer weights, five of the first twenty documents consist mostly of deleted items. In eleven others, most items were created from September 2018 onwards. | We need to establish which requirements still apply and how long items have been observed. |
| 2. The refined norm | Deleted items leave the business scope; A1 to A3 require 90 days of observation; clearing before receipt is assessed only for recorded invoices; the value constraints become one; Timeliness is added as a layer of its own; Rework is widened. 242,895 cases are scored. | Missing invoice receipts fall from 25,857 to 7,931 and missing clearings from 28,086 to 3,153. Every kind of deviation is visible in a constraint, but one combined ranking puts Packaging DF2 first in all five views. | Timeliness contributes 0.050 of the 0.064 mean case deviation score. One concern hides the others, and the company asks about them separately. |
| 3. One Priority Index per layer | The Priority Index is computed under four single-layer views and two combined views, Compliance (Flow, Value, Rework) and Payment performance (adds Timeliness). | Each layer has one clearly leading slice, in three different places. The two combined views put different slices first. | Under refined Compliance, none of the first twenty documents consists mostly of deleted items. Nine still consist mostly of recent items. |

## Step 1: the first norm

| ID | Statement in the challenge description | Constraint | Type | Flow types | Violated in step 1 |
|---|---|---|---|---|---:|
| A1 | "Purchase Items that do require a goods receipt message" | a receipt is recorded | presence | DF1, DF2, consignment | 16,210 of 250,690 |
| A2 | "goods receipt messages and corresponding invoices" (implied) | an invoice receipt is recorded | presence | DF1, DF2, 2-way | 25,857 of 237,236 |
| A3 | "corresponding invoices which are subsequently paid" (implied) | a recorded invoice is cleared | presence | DF1, DF2, 2-way | 28,086 of 211,379 |
| A4 | "3-way matching, invoice after goods receipt" | the invoice receipt does not precede the receipt | order | DF1 | 0 of 11,128 |
| A5 | "Invoices should only be cleared if goods are received" | clearing does not precede the receipt | order | DF1, DF2 | 655 of 183,374 |
| A6 | "there are no invoices on PO level" | no invoice receipt and no clearing on the item | exclusion | consignment | 0 of 14,498 |
| B1 | "the value of the goods receipt message should be matched against the value of an invoice receipt message" | receipt value equals invoice value | balance | DF1, DF2 | 1,633 of 210,370 |
| B2 | "... and the value put during creation of the item" | invoice value equals the value at creation | balance | DF1, DF2 | 1,502 of 210,692 |
| B3 | "match the value at creation (in full or partially until PO value is consumed)" | invoice value is not above the value at creation | balance, one-sided | 2-way | 0 of 687 |
| B4 | "corresponding invoices which are subsequently paid" (implied) | cleared value equals invoice value | balance | DF1, DF2, 2-way | 1,354 of 183,293 |
| C1 | "rework as invoices are wrong" | invoice receipts are not cancelled | singularity | DF1, DF2, 2-way | 6,471 of 237,236 |
| C2 | same | no debit memo and no subsequent-invoice correction | singularity | DF1, DF2, 2-way | 6,098 of 237,236 |

Three constraints have no violation at all (A4, A6, B3). This is a sanity check, not a proof: the company's system may not allow these bookings.

Left out on purpose, with the owner's words as the reason: a limit on the number of receipts or invoices ("there can be many goods receipt messages and corresponding invoices"), and a limit on payment time (the owner asks how long payment takes, not how long is too long).

The layers: **Flow** is about whether and when the prescribed steps happen, **Value** about whether the amounts ordered, received, invoiced and cleared agree, and **Invoice rework** about invoices that had to be corrected.

What the first assessment shows about the norm:

| Observation | Count |
|---|---|
| Recent orders have less observation time | The share without an invoice receipt rises from 6.5% in January to 47.0% in December by creation month. Among items with an invoice receipt, the share without a clearing rises from 1.5% to 90.4% |
| Deleted items are judged as if they were live | of 25,857 cases without invoice receipt, 8,106 are deleted and 12,820 were created from September; 95.8% of deleted 3-way items have no receipt, against 3.1% of the others |
| The value constraints count one deviation several times | 1,331 of 1,498 cases that violate B1, B2 or B4 violate all three |
| A clearing is not always a payment | of 566 cases cleared with no receipt recorded, 376 lack an invoice receipt and 511 carry an invoice cancellation. A clearing can record a reversal |
| Some recorded behaviour has no constraint | 26,489 items with a price or quantity change (25,441 of 33,872 change events before the first invoice receipt); 2,470 items with a cancelled goods receipt; a clearing interval can be measured for 77.2% of invoiced items before the observation rule |

## Step 2: the refined norm

| Change | Caused by | Why in this form |
|---|---|---|
| Deleted items are outside business scope | five of the first twenty documents consist mostly of deleted items | neither a deviation nor a satisfied constraint would be right; both would distort the comparison reference |
| A1 to A3 are evaluated only after 90 days of observation | the log ends before recent items can finish | recent cases stay in the assessment for everything already known about them; 90 days because the share of missing records is flat until the summer and rises in the last three to four months |
| A2 in DF1 waits for a receipt; A3 waits for an invoice and, in 3-way flows, a receipt | one missing step was counted again as the next | each case is asked only the next open question |
| A5 applies only to cases with an invoice receipt | a clearing can also close a cancellation | the concern is paying before the goods arrive |
| One value constraint B1: the largest mismatch among the value pairs | 1,331 of 1,498 cases violated three constraints together | the pairs compare the same few amounts; one disagreement counts once |
| New layer Timeliness (T1). Measure days from readiness to the first clearing at or after readiness. Score zero through the median (44.4 days) and one from the 90th percentile (99.0 days) | the log records clearing intervals | the owner asks how long payment takes; no payment terms are known, so the scale is relative to the log and kept in a layer of its own |
| Rework gains C3 (price or quantity changes) and C4 (cancelled goods receipts) | recorded corrections on orders and receipts had no constraint | the owner asks about rework "etc."; counts of receipts or invoices remain no deviation |
| A layer weight is divided equally among its constraints; these fixed raw weights are normalised once over the evaluated constraints of each case | layers have different numbers of constraints | this follows the fixed constraint-weight definition in Section III; unavailable evidence can change a layer’s effective contribution |
| Consignment cases are compared with other consignment cases | only Flow and Rework apply to them | scores built from different constraints should not share one reference |

| ID | Layer | In scope | Evaluated | Violated | Share of evaluated |
|---|---|---:|---:|---:|---:|
| A1 | Flow | 241,860 | 205,764 | 2,901 | 1.41% |
| A2 | Flow | 228,488 | 193,896 | 7,931 | 4.09% |
| A3 | Flow | 210,772 | 166,770 | 3,153 | 1.89% |
| A4 | Flow | 14,853 | 11,121 | 0 | 0% |
| A5 | Flow | 182,715 | 182,715 | 255 | 0.14% |
| A6 | Flow | 14,076 | 14,076 | 0 | 0% |
| B1 | Value | 228,819 | 211,068 | 1,659 | 0.79% |
| T1 | Timeliness | 210,772 | 160,677 | 80,312 | 49.98% |
| C1 | Rework | 228,819 | 228,819 | 6,431 | 2.81% |
| C2 | Rework | 228,819 | 228,819 | 6,058 | 2.65% |
| C3 | Rework | 242,895 | 242,895 | 25,975 | 10.69% |
| C4 | Rework | 241,860 | 241,860 | 2,395 | 0.99% |

Only evaluated constraints contribute to the score. Of the 25,857 first-pass A2 deviations, 8,106 items were deleted, 331 lacked the required DF1 receipt, and 9,489 had fewer than 90 days of observation. This leaves 7,931 deviations among 193,896 evaluated items.

T1 starts at the first invoice receipt in two-way matching and the later of the first invoice receipt and first receipt in three-way matching. It requires a clearing at or after this start and at least 100 days from the start to 28 January 2019.

Median clearing intervals in days: Packaging about 71; Latex & Monomers, Specialty Resins, Solvents and Additives 55 to 58; Trading & End Products 27; Sales and Logistics 24; CAPEX & SOCS 17. The pattern looks like payment terms that differ by category. The log has no due dates, so a Timeliness deviation means "cleared more slowly than most invoices in this log", not "late".

## Step 3: one Priority Index per layer

Figure 5 includes each slice ranked first or second in at least one of the six views of the invoiced flows. The table adds the number of cases scored under Rework in brackets. Ties use scored-case count descending, then slice label, with missing labels last when both priority and count are equal.

| Slice | Flow | Value | Timeliness | Rework | Compliance | Payment performance |
|---|---:|---:|---:|---:|---:|---:|
| Logistics, DF1 (4,565) | 986 | 1,200 | 0 | 28 | 691 | 400 |
| Trading & End Products, DF2 (20,147) | 176 | 0 | 0 | 458 | 230 | 0 |
| Packaging, DF2 (92,361) | 0 | 0 | 15,465 | 0 | 0 | 3,941 |
| Logistics, DF2 (614) | 182 | 0 | 0 | 0 | 45 | 14 |
| Trading & End Products, DF1 (837) | 30 | 40 | 0 | 7 | 24 | 0 |
| Missing spend area, DF2 (2,526) | 24 | 0 | 0 | 38 | 20 | 0 |
| Titanium Dioxides, DF2 (858) | 20 | 0 | 16 | 13 | 8 | 1 |

Any two single-layer views share at most two slices in their shortlists of up to five positive-priority slices. Timeliness has four positive-priority slices under the baseline settings. The Compliance view puts Logistics DF1 first; the Payment performance view puts Packaging DF2 first.

The 3,289 items without a spend-area label are retained as explicit slices, separately by flow type, in both assessments. In the refined assessment, the DF2 slice with a missing spend area ranks second for Rework (Priority Index 38.1; 2,526 scored items). Its records can be inspected, but the missing classification should be checked before assigning the investigation to a purchasing team. Retaining these slices leaves the named slices' Priority Index values and the leading findings unchanged.

## Findings

Figure 6 compares rates by constraint. Its last row includes all items evaluated for that constraint in the invoiced flows. The rates labelled *elsewhere* below exclude the slice being discussed.

| # | Finding | Evidence | First check |
|---|---|---|---|
| 1 | Logistics DF1, missing invoice receipts (A2) | 2,080 of 3,744 items (55.6% versus 3.1% elsewhere). The slice accounts for 1.9% of evaluated items and 26.2% of missing invoice receipts (Figure 7). | Look for carrier invoices without an order reference. |
| 2 | Logistics DF1, amounts disagree (B1) | 1,393 of 1,825 items (76.3% versus 0.1% elsewhere). Comparing the first invoice with summed service entries removes 956 deviations and adds 262. The Value Priority Index falls from 1,200 to 329 (Figure 8). | Confirm the posting convention before changing B1. |
| 3 | Trading & End Products DF2, order changes (C3) | 4,897 of 20,147 items (24.3% versus 9.6% elsewhere). Of 7,724 changes, 6,222 precede the first invoice receipt. Vendor 0197 accounts for 2,059 changed items. | Examine price and quantity changes with the buyers. |
| 4 | Packaging DF2, long clearing intervals (T1) | 51,277 of 67,901 items (75.5% versus 31.3% elsewhere). Four vendors account for 84% of the sum of vendor Priority Index values. For vendor 0136, twelve dates account for 10,271 of 10,425 first clearings at or after readiness. | Compare agreed terms with clearing dates and payment runs. |
| 5 | Cancellations without original postings (C1, C4) | All 184 items of document 4507021416 show both cancellations. Across the log, 817 items in 170 documents show this pattern. Two vendors account for 442 of them (Figure 9). | Trace original postings to distinguish returns, corrections and omitted events. |

Document and vendor rankings use the mean of all scored cases as their comparison reference, because these groups can mix flow types. Spend-area and flow-type rankings use separate invoiced and consignment populations.

Documents: under the Compliance view 17,611 of 74,382 assessed documents have a positive Priority Index, and 5,568 of them hold 80% of it. The first document is 4507021416. In the whole-log vendor ranking under Rework, 0197 leads with a Priority Index of 226, ahead of 0176 at 60.

The notebook gives, for each finding, possible explanations and possible actions. These come from general purchasing practice and depend on the outcome of the first check.

## Checks

- **Slicing scheme.** 63 schemes built from one to three of seven case attributes were compared per layer by their concentration (Priority Index of the five leading slices divided by the attainable priority). The stabilised Priority Index with shrinkage constant 20 is used. Spend area and flow type is within a few points of the best scheme in every layer: Flow 0.24 against 0.30, Value 0.91 against 0.91, Timeliness 0.61 against 0.63, Rework 0.16 against 0.18. It is not the best scheme in any single layer; spend area alone, or with company, is slightly better for Flow and Rework. The flow type is kept because it decides which constraints apply and separates Logistics DF1 from Logistics DF2.
- **Assessment settings.** Seven settings were changed one at a time (evidence after 60 and 120 days; three alternative scales of the lag constraint; balance tolerance 5%; singularity saturation at 5). Value and Rework retain all five positive-priority slices. Flow and Compliance retain at least four of their five. The first-three order changes for Flow at 60 days and for Rework at singularity saturation five. The baseline Timeliness shortlist has four entries; one to four remain under the changed settings, with Packaging always first.
- **Drill-down.** Figure 7 follows two Logistics DF1 items. For the first, the notebook shows the state and deviation score of every constraint. Inspecting the leading document produced Finding 5.

## What stays open

- The log shows where records deviate from the constraints, not why. An invoice may be missing or only not linked; a payment may be late or on agreed terms; values may be wrong or recorded by a convention.
- A clearing can record a payment, reversal or credit offset. The log has no payment event, no due dates, no payment terms and no links that say which invoice belongs to which receipt.
- The norm was refined on the log it is applied to; there is no second log on which the refined norm could be tested. The requirements were read from a text, not agreed with the company.
- The norm does not see what is unusual without violating a constraint. It uses the first event of a kind and counts of events, not matched receipt, invoice and payment cycles.
- The scale of Timeliness, the 90 days of observation, the 1% value tolerance and the saturation at three events are settings. The checks show which results depend on them. With 90 days, an invoice on longer terms can be assessed as not cleared: about one cleared case in eight takes longer than 90 days.
- The findings are places to look, not confirmed problems.
- Three constraints of the first norm rest on what the owner's text implies (A2, A3, B4).

## Additional tests

The package also holds reference assessments of three logs with expected values, used as regression tests. They use other norms and are listed in [`tests/evaluation/EXPECTED_VALUES.md`](tests/evaluation/EXPECTED_VALUES.md).
