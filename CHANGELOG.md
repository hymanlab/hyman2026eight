# Changelog

All notable changes to this project are documented here.

## [1.0.0] — 2026-03-17 (Submission)

### Repository
- Complete CGR package per COR/CGR v3 Protocol
- Core analysis module `src/cmi_analysis.py` with mathematical docstrings
- 18-test suite covering CF computation, classification, CMI, and canonical survey
- Verification script reproducing Table 3 benchmark values
- Canonical 996-base survey data (`data/survey_calibrated.json`)
- All 11 publication figures in `figures/`

### Manuscript (Post-GSR/SMR/SPRE Enhancement)
- GSR Structural Tightness Score: 93.6/100
- SMR composite: 94/100
- 18 total changes from 7-session enhancement program

### Changed
- BibTeX: 3 citation keys renamed to Google Scholar convention
- BibTeX: 35 annote fields stripped; structural repair
- Fig 3 (CF bar chart) removed from SI as redundant with Table 4
- §1.3 map paragraph enhanced with SI structure mention
- §1.4 prior work paragraph split for readability
- Fig 5 caption: mean beta corrected (1.43 to 1.59)
- Prefactor scatter caption expanded to describe all 4 panels
- Obs 3.6 verification boilerplate condensed (5 verbose instances to bare refs)
- Hessian spectral paragraph condensed (line 609)
- Post-proof epistemic paragraph condensed (lines 708-712)
- §3.3 roadmap sentence added
- Threshold justification paragraph shortened
- Roth remark folded into parenthetical
- §1.3 Contribution 2 intuition sentence added

### Figures Regenerated
- Fig 1: in-figure title removed
- Fig 2: informal annotations toned down for JNT
- Fig 7: classification counts corrected (774/138/84)
- Fig 8: threshold corrected (8.4%)
- Fig 9: legend counts corrected (774/138/84)
- Prefactor histogram: duplicate beta panel removed

## [vFINAL12] — 2026-03-17

### Fixed
- SI §9.8: persistence rate 8.3% corrected to 8.4%
- 6-AI external review fixes applied

## [vFINAL10] — 2026-03-16

### Added
- Complete 6-AI panel review (Claude, GPT-5, DeepSeek, Grok, Gemini, Perplexity)
- Unanimous Minor Revision / Accept recommendation

## [v1.0-initial] — 2026-02-15

### Added
- Initial CGR with core analysis code and old survey data
- 12 original figures (pre-correction)
