# Original random calibration audit (v1)

This result is preserved from the first completed blinded 100-case human
audit. It used deterministic round-robin sampling across instrument and
calibration category, without stratifying on the GPT-5-mini judgment.

- Cases: 100 (52 NLA, 48 VEA)
- Human labels: 98 NO, 2 YES, 0 UNCLEAR
- GPT-5-mini labels: 95 NO, 3 YES, 2 UNCLEAR
- Raw agreement: 95/100 (0.95)
- Cohen's kappa: 0.2690058479532159
- Gwet's AC1, computed post hoc as a prevalence diagnostic: 0.948238826056575
- NLA coherence annotations: 52/52 COHERENT

The low kappa despite 95% raw agreement is the expected prevalence paradox
when almost every item receives the same label. This audit remains a
descriptive population-prevalence check. It is not used to waive the frozen
kappa threshold. The v2 gate uses a separately blinded packet stratified to
50 GPT NO, 25 GPT YES, and 25 GPT UNCLEAR cases so that agreement on rare and
ambiguous cases is actually tested.

