# Changelog

## Unreleased — evaluation correction, 10 December 2026

- The BPIC19 story and paper figures now use the fixed raw constraint weights of Section III in both passes. Layer contributions use the same per-case denominator as the case score. The alternative layer-balanced helper remains available but is not used for these results.
- Recalculated combined-view priorities: Compliance 690.6 (Logistics DF1), Payment performance 3940.8 (Packaging DF2). Single-layer results are unchanged.
- Documents and vendors use one reference over all scored cases; spend/flow rankings retain separate invoiced and consignment populations. Under Compliance, 5,568 of 74,382 documents account for 80% of priority.
- Updated the explanatory figures and added missing-evidence scoring regression tests.

## 2.0.0 — 22 November 2026

- Case scores now mean deviation (higher is worse), consistent with Sections II–IV of the revised paper. Slice gaps and stabilised gaps use slice minus reference; layer contributions sum directly to the score. Optional complementing is presentation only. This is a breaking change to the semantics of score fields, including supplied DataFrames and exported means.
- Updated the independent reference arithmetic, examples, expected score values and regression checks. Priority Index values and constraint assessments are preserved for unchanged inputs.
- The BPIC'19 story retains missing spend areas as explicit slices, declares deterministic ties, and compares only positive-priority shortlists. Notebook outputs and figures are regenerated from the original log.


The method and primary evaluation are frozen to the paper *WISE: Actionable Norm-Based Scoring for Process Mining*. A change to a printed number, norm, adapter configuration or expected value requires a new numbered version; tags are never moved. Notebook and documentation revisions that preserve those results are recorded separately below. Use the newest version listed below; each entry says what differs from the version before it.

## 1.0.1

The same method, evaluation settings, computed values and expected values as version 1.0.0 (manuscript dated 11 October 2026). The norm files, adapter configurations and scripts are those of 1.0.0.

### Repository revision — 12 November 2026

- Added the evaluation notebook `notebooks/WISE_BPIC19_Evaluation_Story.ipynb` with its functions in `notebooks/wise_story.py`. It applies WISE to the BPI Challenge 2019 log step by step and is the notebook to start with. It defines its norms itself and does not change the package.
- The analysis notebooks for the other BPI Challenge logs moved to `notebooks/additional_datasets/` together with `bpic_analysis.py` and `bpic_datasets.json`.
- Removed `WISE_Evaluation.ipynb`, `WISE_Section_V_Evaluation.ipynb`, `evaluation_analysis.py`, `BPIC2019_PurchaseToPay_Extended.ipynb`, the notebook guide, the Mac guide, the extension notes and the two environment scripts. They remain available in the state tagged 1.0.1. Installation and data are described in the README, which is now the only guide.
- `EVALUATION.md` now summarises the evaluation on BPI Challenge 2019 that the notebook carries out. The tables of expected values of the reference assessments moved to `tests/evaluation/EXPECTED_VALUES.md`.
- The evaluation notebook explains the reason for each step and uses the terms of the method throughout.
- The package, the scripts, the tests, the norm files, the adapter configurations and the expected values are unchanged.

### Notebook revision — 17 October 2026

- Added an executed Section V walkthrough with source-log diagnostics, criterion explanations, original event records, comparisons and separately labelled parameter sensitivity. The primary configuration and expected paper values remain unchanged.
- Simplified the paper result notebook's setup and explanations. Both evaluation notebooks contain plain Python cells, identify Urszula Jessen as notebook author and fail verification when required results are missing or differ.
- The Jupyter launcher opens the walkthrough. The existing result catalogue remains available for all 38 result items.

### Fixed

- A calculation record and `paper.input_identity` name the input by the catalogued file name, size and SHA-256, and state the name of the file as it was found in a field of its own (`file_as_found`). A log is found by its name without regard to letter case and verified by size and checksum; in 1.0.0 the record took the name of the file it had found, so a copy of a log under a name in another letter case gave a record with that name and made one case of the dataset evaluation test fail. No computed value was affected.

### Changed

- The notebooks under `notebooks/` are brought in line with the library of the same version: the paper's notebook (`WISE_Evaluation.ipynb`), the environment script, the notebook guide and the three extended notebooks use the result functions, tables and figures as this library numbers them, and every notebook that checks the library version checks for this one.
- The version number, where it is stated: `src/wise/_version.py`, `CITATION.cff`, `README.md` and `EVALUATION.md`. `EVALUATION.md` was produced again with this version; its tables are the same as in 1.0.0.

### Evaluation results

As in 1.0.0: 38 result items with 259 printed values, and every computed value agrees with the printed one at the printed precision.

## 1.0.0

The method and evaluation settings of the October 2026 paper (manuscript dated 11 October 2026). The values printed in that paper are computed with this version: to check them, use the state of the repository tagged 1.0.0. The paper's notebook, the environment script and the extended notebooks under `notebooks/` of this tag were written against an earlier list of result functions and do not work with the library of the tag; version 1.0.1 corrects this.

### Contents

- The method of Section 4 as the package `wise`: the event log and its case-level primitives; the constraint types presence, lag, balance, occurrence limit and exclusion, and the metric constraint on a case attribute; applicability rules for business scope; the process norm with layers and views and its JSON document format; case scoring in the flat and the layer-balanced mode with layer contributions and weighted evidence coverage; the Priority Index with the small-slice adjustment and exposure scaling; the signed layer contributions to the aggregate penalty gap; the running example of Tables 3 and 4 and the illustration of Section 3 (Figure 2).
- The evaluation of Section 5 and Appendix B as the subpackage `wise.evaluation`: the domain adapters for BPI Challenge 2019, BPI Challenge 2013 (incidents) and BPI Challenge 2017 with their configurations; the serialised native norms; the input catalogue with source identities and input hashes; the reference arithmetic and the replay with the numerical check of Section 5.6 (nine primary view evaluations, eighteen mode–view combinations, each at γ = 0 and γ = 20) and with three further checks per application (complete cases reordered, norm serialised and read back, whole-case context attached); one function per result item, table and figure; a calculation record for each application, with the parts that Appendix B.2 lists; the expected values of every result item and compact aggregate reference tables.
- `scripts/evaluate_paper.py`, the notebooks, unit tests, constructed contract tests and the dataset evaluation test.

### Evaluation results

38 result items (35 numeric or textual results, 3 figures) with 259 printed values. Every computed value agrees with the printed one at the printed precision. One of them, the largest absolute difference of the consistency check of Section 5.6, is a floating-point residual whose digits depend on the machine and on the versions of NumPy and pandas; it is compared by its order of magnitude, and the dataset evaluation test asserts that it is below the declared tolerance of 10⁻⁸. See [Evaluation results](EVALUATION.md) and the [evaluation notebook guide](notebooks/README.md).

### Relation to `wise-pm`

The code was derived from the full library `wise-pm` and reduced to what the paper uses: the method modules from the development line that follows version 0.1.0, the adapters, configurations and reference arithmetic from its evaluation directory (commit `52cc4b2e9a3c94ec6f8e8ba5874f220a3155f484`). On logs and norms that use only what both libraries implement, this library, `wise-pm` 0.1.0 and the development line give identical violations, scopes, scores, layer contributions and rankings.

Not taken over: the command-line interface; derived case attributes and their recipes; the diagnostics for censoring, replication and timestamps; the precedence constraint; the options of constraints that the paper does not define (scoped counts, activation and response variants of the lag, censoring, aggregations other than the sum, the low direction of a metric); the applicability operators `not`, `ne`, `not_in`, `isna`, `notna`, `regex`, `has` and `lacks`; a fixed comparison reference, a minimum slice size and a lower bound in the ranking; period comparison, shrinkage estimation, the hotspot typology, view agreement, penalty mass and concentration helpers; readers for other norm document versions and the migration between them; the twelve evaluation configurations that the paper does not report.

Where this library differs in behaviour, it follows the text of the paper:

- **Default scoring mode.** A norm that does not state its mode is scored flat, the primary mode of Sections 4.4 and 5.1. `wise-pm` defaults to layer-balanced. Every shipped norm states its mode.
- **Lag bound.** A lag constraint states `delta` and `width`; there is no default, and the width is positive (δ ≥ 0, Δ > 0 in Section 4.2). The saturation width of every graded constraint is positive.
- **Missing amounts.** A balance constraint has no value for a case in which a selected event lacks a usable number; the amount is not replaced by zero (Section 4.1). In `wise-pm` such an amount counts as zero.
- **Business scope.** A case whose applicability rule reads a missing attribute has unknown scope, is not scored on the constraint and carries the reason `scope_unknown`. The retained operators (`in`, `eq`, `gt`, `gte`, `lt`, `lte`, with `all` and `any`) select the same cases as in `wise-pm`.
- **Norm documents.** Read and written in schema version 3 only, with `"missing_values": "three_valued"`. A version 3 document of `wise-pm` is read when it uses only what this library implements.
- **Coverage and signed layer contributions.** `ScoreResult.coverage(view)` and `wise.layer_contributions(...)` are part of the library, as Sections 4.4 and 4.5 and Appendix A.3 define them. In `wise-pm` the same arithmetic is done by its evaluation code.
- **Ranking record.** `wise.prioritize` returns a record with the ranked table and the comparison settings (grouping, view, scale, γ, comparison reference, norm fingerprint, tie order), as Appendix A.4 asks.
- **Native norms.** The native norm of an application carries the identifier and version of its adapter configuration (`wise-bpic19-transparent-ten-v1`, `wise-bpic2013-transfer-six-v1`, `loan_application_recorded_concerns_v1`) and names the configuration file that holds the criteria definitions.
- **Adapters.** Reduced to the applications of the paper: the BPIC'19 adapter without the sensitivity and resampling runs that the paper does not print, the BPIC'13 adapter to the incident log, the lending adapter to BPI Challenge 2017. They read XES with the standard library and refuse a file that declares a document type or an entity. The BPIC'19 adapter counts distinct user identities after removing surrounding whitespace and differences of letter case, as Appendix B.1 states the rule for resource identities; the log has no identities that differ only in this way, so no value changes.
- **Section 5 analysis, figures and checks.** The interval medians, the worked purchase-order item, the vendor concentration, the document shortlists with their overlaps, the comparisons with the small-slice adjustment and the three figures are computed by `wise.evaluation.paper` and `wise.evaluation.figures`; the numerical check of Section 5.6 and three further checks per application by `wise.evaluation.replay`; the calculation record by `wise.evaluation.paper.calculation_record`.
- **Examples.** In the running example the layers carry the names of Table 3, and the purchase-order events carry an amount; the values of Table 4 are unchanged. The illustration of Section 3 is added.
