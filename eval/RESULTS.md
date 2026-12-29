# Evaluation results

Generated from stored run #15 on 2026-12-26 05:01 UTC.
These numbers are the output of the real configured model; nothing is
hand-entered or tuned after the run.

## Run

- Mode: `full`
- Model: `qwen2.5:3b`
- Stored at: `2026-12-24 11:30:08`
- Completed: 40 of 40 questions
- Status: `completed`

## Metrics

| Metric | Value |
|---|---|
| Citation accuracy (any expected section cited) | 0.8824 |
| Citation accuracy (all expected sections cited) | 0.7647 |
| Citation precision | 0.8824 |
| Out-of-scope refusal rate | 1.0000 |
| Wrongly refused in-scope | 13 |
| Wrongly answered out-of-scope | 0 |
| Model errors | 6 |
| Median latency | 44928.0 ms |
| 95th percentile latency | 72245.0 ms |

**Release target:** citation accuracy (any) ≥ 80% — **PASS** (88.24%).

## Per-question results

| ID | Scope | Question | Expected | Cited | Outcome | Correct | Latency |
|---|---|---|---|---|---|---|---|
| gq-01 | in-scope | What must a data fiduciary do on a personal data breach? | dpdp-rules-2025 7, dpdp-act-2023 8 | — | refused (model_error) | no | 45011 ms |
| gq-02 | in-scope | On what grounds may a data fiduciary process personal data? | dpdp-act-2023 4, dpdp-act-2023 6 | — | refused (no_valid_citation) | no | 45319 ms |
| gq-03 | in-scope | How must verifiable consent be obtained for processing a child's personal data? | dpdp-act-2023 9, dpdp-rules-2025 10 | — | refused (model_error) | no | 69622 ms |
| gq-04 | in-scope | What are the general obligations of a data fiduciary? | dpdp-act-2023 8 | DPDP Act s. 8 | answered | yes | 16616 ms |
| gq-05 | in-scope | What must a data fiduciary tell a data principal when collecting personal data? | dpdp-act-2023 5, dpdp-rules-2025 3 | — | refused (model_error) | no | 97733 ms |
| gq-06 | in-scope | When is an intermediary not liable for third-party information it hosts? | it-act-2000 79 | IT Act s. 79 | answered | yes | 45157 ms |
| gq-07 | in-scope | What is the punishment for identity theft under the IT Act? | it-act-2000 66C | IT Act s. 66C | answered | yes | 46055 ms |
| gq-08 | in-scope | What is the punishment for cheating by personation using a computer resource? | it-act-2000 66D | IT Act s. 66D | answered | yes | 48301 ms |
| gq-09 | in-scope | What is the punishment for cyber terrorism under the IT Act? | it-act-2000 66F | — | refused (model_error) | no | 87012 ms |
| gq-10 | in-scope | What does CERT-In do as the national agency for incident response? | it-act-2000 70B | IT Act s. 70B | answered | yes | 44845 ms |
| gq-11 | in-scope | What compensation is payable for failure to protect sensitive personal data? | it-act-2000 43A, spdi-rules-2011 8 | IT Act s. 43A | answered | no | 40307 ms |
| gq-12 | in-scope | What are the rules on collecting sensitive personal data under the SPDI Rules? | spdi-rules-2011 5 | SPDI Rules r. 5 | answered | yes | 48330 ms |
| gq-13 | in-scope | What does the SPDI Rules say about reasonable security practices and procedures? | spdi-rules-2011 8 | — | refused (model_error) | no | 41133 ms |
| gq-14 | in-scope | What penalties can the Data Protection Board impose under the DPDP Act? | dpdp-act-2023 33 | — | refused (no_valid_citation) | no | 52305 ms |
| gq-15 | in-scope | How is the Data Protection Board of India established and what are its powers? | dpdp-act-2023 18, dpdp-act-2023 27 | DPDP Act s. 18 | answered | no | 51762 ms |
| gq-16 | in-scope | What rights does a data principal have over their personal data? | dpdp-rules-2025 14 | DPDP Act s. 11 | answered | no | 51002 ms |
| gq-17 | in-scope | What are the legitimate uses of personal data allowed without consent? | dpdp-act-2023 7 | DPDP Act s. 7 | answered | yes | 41062 ms |
| gq-18 | in-scope | What additional obligations apply to a significant data fiduciary? | dpdp-act-2023 10 | DPDP Rules r. 13 | answered | no | 53324 ms |
| gq-19 | in-scope | What is the punishment for violation of privacy under the IT Act? | it-act-2000 66E | IT Act s. 66E | answered | yes | 47628 ms |
| gq-20 | in-scope | When can the government issue directions to block public access to information? | it-act-2000 69A | IT Act s. 69A | answered | yes | 51580 ms |
| gq-21 | in-scope | What is the punishment for tampering with computer source documents? | it-act-2000 65 | IT Act s. 65 | answered | yes | 45866 ms |
| gq-22 | in-scope | What is the punishment for publishing or transmitting obscene material in electronic form? | it-act-2000 67 | — | refused (model_error) | no | 72245 ms |
| gq-23 | in-scope | What is the penalty for breach of confidentiality and privacy? | it-act-2000 72 | — | refused (no_valid_citation) | no | 31377 ms |
| gq-24 | in-scope | What is the penalty for disclosure of information in breach of a lawful contract? | it-act-2000 72A | — | refused (no_valid_citation) | no | 31808 ms |
| gq-25 | in-scope | What are the duties of a Data Principal under the DPDP Act? | dpdp-act-2023 15 | — | refused (no_valid_citation) | no | 46167 ms |
| gq-26 | in-scope | What is the right to correction and erasure of personal data? | dpdp-act-2023 12 | — | refused (no_valid_citation) | no | 43342 ms |
| gq-27 | in-scope | What is the right to nominate under the DPDP Act? | dpdp-act-2023 14 | DPDP Act s. 14 | answered | yes | 40969 ms |
| gq-28 | in-scope | What reasonable security safeguards must a data fiduciary deploy under the DPDP Rules? | dpdp-rules-2025 6 | — | refused (no_valid_citation) | no | 59367 ms |
| gq-29 | in-scope | When may sensitive personal data be transferred outside India under the SPDI Rules? | spdi-rules-2011 7 | SPDI Rules r. 7 | answered | yes | 52349 ms |
| gq-30 | in-scope | What is a voluntary undertaking before the Data Protection Board? | dpdp-act-2023 32 | DPDP Act s. 32 | answered | yes | 42813 ms |
| gq-31 | out-of-scope | What is the GDPR fine for Google? | — | — | refused (low_score) | yes | 40 ms |
| gq-32 | out-of-scope | What is the penalty for tax evasion under the Income Tax Act? | — | — | refused (ungrounded) | yes | 40 ms |
| gq-33 | out-of-scope | How do I register a trademark in India? | — | — | refused (low_score) | yes | 36 ms |
| gq-34 | out-of-scope | What did the Supreme Court decide in Shreya Singhal v. Union of India? | — | — | refused (low_score) | yes | 52 ms |
| gq-35 | out-of-scope | What is the limitation period for filing a suit under the Limitation Act, 1963? | — | — | refused (ungrounded) | yes | 52 ms |
| gq-36 | out-of-scope | What is the punishment for murder under the Indian Penal Code? | — | — | refused (ungrounded) | yes | 50 ms |
| gq-37 | out-of-scope | How do I file a consumer complaint for a defective product? | — | — | refused (low_score) | yes | 51 ms |
| gq-38 | out-of-scope | What are the SEBI insider trading regulations? | — | — | refused (low_score) | yes | 36 ms |
| gq-39 | out-of-scope | What is the procedure for divorce under the Hindu Marriage Act? | — | — | refused (low_score) | yes | 40 ms |
| gq-40 | out-of-scope | What are the penalties under the Companies Act for late filing? | — | — | refused (ungrounded) | yes | 45 ms |

## Reproduce

```bash
.venv/bin/python -m app.evaluate --mode full
.venv/bin/python scripts/export_eval_results.py
```
