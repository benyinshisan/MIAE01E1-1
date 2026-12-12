# LaTeX course report revision

Prepared by **陈博文 2260031814**, 2026-12-12.

The report now uses the arxiv-style LaTeX template and follows the presentation's progression from pixel-based learning to reproduction, legal opponent interventions, and search-assisted adaptation. All three team members retain their names, student IDs, and contribution statements.

## Changes

- Rewrote the manuscript as a nine-page English paper with four figures and eight tables, mathematical definitions, numbered cross-references, and a BibTeX bibliography.
- Separated the primary reproduction from the matched duration baseline, clarified the uncertainty unit, and interpreted equal-frame gains through their reported confidence intervals.
- Moved administrative and file-level audit material out of the paper; retained experimental controls and limitations that determine the interpretation of results.
- Added editable LaTeX sources, a complete source archive, template and font licenses, and compilation instructions. Updated the report entry points.

## Validation

Compiled the manuscript and independently compiled the extracted source archive. Inspected all nine rendered pages. Verified resolved citations and cross-references, correct extraction of all three Chinese author names, and absence of external URL annotations or hash strings in the PDF. The revision uses the existing experimental records.

## Review fixes

- Scoped the abstract's 4,500-game evaluation to all learning arms; the Indago subset covers 900 games.
- Identified the Q-value diagnostic checkpoint as the 2.5M RTX 4070 retrain of seed 1 (final 30-game mean −14.867), distinct from the archived seed-1 score of 8.467.
- Repaired two repository references that the report rewrite had invalidated, and completed the source-package contents list.
