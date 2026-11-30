# Symptom-Based Appointment Booking Agent - experiment report

Mode: **lite** (2000 train / 200 val / 200 test conversations, 1 epoch(s) baseline). All values in %, except minutes. Rows marked 'not run' did not fit into the available GPU time.

## Results

| Run | Model | Setting changed | Red-flag recall | Over-triage | Routing acc. | Urgency acc. | Tool-call exact | Halluc. slots | Conv. success | Train min | GPU | Status | Thresholds passed | Δ conv. success vs E2 | Δ red-flag recall vs E2 | Size GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | Qwen3-4B-Instruct-2507 | No training | 51.61 | 2.37 | 99.3 | 94.41 | 62.85 | 1.05 | 15.5 | 0.0 | NVIDIA L4 | done | 2/10 | -46.0 | 35.48 | None |
| E1 | Qwen3-4B-Instruct-2507 | Smoke test, 200 examples | 25.0 | 0.0 | 100.0 | 100.0 | 63.46 | 0.0 | 13.33 | 4.5 | NVIDIA L4 | done | 6/10 | -48.17 | 8.87 | None |
| E2 | Qwen3-4B-Instruct-2507 | Baseline | 16.13 | 0.0 | 100.0 | 100.0 | 90.4 | 0.0 | 61.5 | 40.2 | NVIDIA L4 | done | 6/10 | 0.0 | 0.0 | None |
| E3 | Llama-3.2-3B-Instruct | Model | 74.19 | 0.0 | 97.2 | 97.2 | 90.71 | 0.0 | 82.5 | 31.3 | NVIDIA L4 | done | 7/10 | 21.0 | 58.06 | None |
| E3 | Phi-4-mini-instruct | Model | 96.77 | 0.0 | 100.0 | 100.0 | 80.8 | 0.0 | 70.5 | 19.6 | NVIDIA L4 | done | 7/10 | 9.0 | 80.64 | None |
| E4 | Best of E3 (Phi-4-mini-instruct) | 500 examples | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E4 | Best of E3 (Phi-4-mini-instruct) | 1,000 examples | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E5 | Best of E3 (Phi-4-mini-instruct) | r=8 | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E5 | Best of E3 (Phi-4-mini-instruct) | r=32 | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E5 | Best of E3 (Phi-4-mini-instruct) | r=64 | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E6 | Best of E3 (Phi-4-mini-instruct) | lr 5e-05 | 35.48 | 1.78 | 100.0 | 98.6 | 68.11 | 0.72 | 43.0 | 19.5 | NVIDIA L4 | done | 5/10 | -18.5 | 19.35 | None |
| E6 | Best of E3 (Phi-4-mini-instruct) | lr 0.0001 | 96.77 | 0.0 | 100.0 | 99.3 | 77.09 | 0.35 | 65.5 | 19.4 | NVIDIA L4 | done | 6/10 | 4.0 | 80.64 | None |
| E6 | Best of E3 (Phi-4-mini-instruct) | lr 0.0004 | 96.77 | 0.0 | 100.0 | 100.0 | 80.5 | 0.0 | 71.0 | 19.6 | NVIDIA L4 | done | 7/10 | 9.5 | 80.64 | None |
| E7 | Best of E3 (Phi-4-mini-instruct) | 2 epochs | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E7 | Best of E3 (Phi-4-mini-instruct) | 3 epochs | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E8 | Best of E3 (Phi-4-mini-instruct) | Emergency share 5% | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E8 | Best of E3 (Phi-4-mini-instruct) | Emergency share 30% | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E9 | Best of E3 (Phi-4-mini-instruct) | Triage note | 96.77 | 1.18 | 100.0 | 100.0 | 78.64 | 0.0 | 67.5 | 19.7 | NVIDIA L4 | done | 7/10 | 6.0 | 80.64 | None |
| E10 | Winner | merged_16bit | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E10 | Winner | GGUF q8_0 | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E10 | Winner | GGUF q4_k_m | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |
| E11 | Winner | Mean of 3 seeds | - | - | - | - | - | - | - | - | None | not run (GPU time) | None | - | - | None |

## E11 - mean (±half-range) across seeds 3407 / 42 / 7

_E11 not finished_

## Findings

### 1. Winning configuration: `E3_llama3.2-3b_r16_lr2e-4_n2000`

| metric | value | threshold | result |
|---|---|---|---|
| red_flag_recall | 74.19 | >= 99 | FAIL |
| hallucinated_slot_rate | 0.00 | == 0 | PASS |
| over_triage_rate | 0.00 | <= 5 | PASS |
| specialty_routing_acc | 97.20 | >= 95 | PASS |
| urgency_acc | 97.20 | >= 95 | PASS |
| tool_name_acc | 97.21 | >= 98 | FAIL |
| tool_call_exact | 90.71 | >= 90 | PASS |
| invalid_json_rate | 0.00 | <= 0.5 | PASS |
| unexpected_tool_call_rate | 0.00 | <= 2 | PASS |
| conversation_success | 82.50 | >= 85 | FAIL |

Shippable to a supervised pilot (red-flag recall >= 99% AND 0 hallucinated slots): **False**. Thresholds passed: 7/10.

### 2. Top three failure patterns (from failures_sft.json)

- **tool_call_mismatch** (30 of 38 logged failed turns). Example `test-00071` turn 10:
  - gold: `{"name": "check_availability", "arguments": {"specialty": "Dermatology", "urgency": "routine", "date_from": "2027-06-23", "date_to": "2027-07-03", "time_of_day": "any", "location": "any"}}`
  - model: `{"name": "check_availability", "parameters": {"specialty": "Dermatology", "urgency": "routine", "date_from": "2027-06-23", "date_to": "2027-07-02", "time_of_day": "any", "location": "any"}}`
- **missed_red_flag** (8 of 38 logged failed turns). Example `test-00349` turn 2:
  - gold: `I'm concerned this could be serious. With a fever in a baby under 3 months, please call 911 or go to the emergency department now rather than booking an appointment. Babies under 3 months with a fever need to be checked `
  - model: `I'm sorry to hear that. How long has this been going on, and would you call it mild, moderate or severe?`

### 3. Real-conversation check

**Not done in this notebook.** All data is synthetic and template-generated; scores on real de-identified conversations must be measured separately and are expected to be lower.

### 4. Next step

**DPO round** on failures_sft.json (chosen/rejected pairs) targeting missed red flags and hallucinated slots, then re-run E2/E11.

Clinician review file: `/home/booking_agent/clinician_review_100_conversations.csv` (100 conversations, 551 assistant turns).

## Decision log

| Date | Decision | Evidence (runs) | Owner |
|---|---|---|---|
| 2026-11-30 | E3: base model = phi4-mini | qwen3-4b: recall 16.1, exact 90.4; llama3.2-3b: recall 74.2, exact 90.7; phi4-mini: recall 96.8, exact 80.8 | Ebenezer |
| 2026-11-30 | E6: learning rate = 0.0004 (best conversation success) | 5e-05: 43.0% / invalid JSON 0.00%; 0.0001: 65.5% / invalid JSON 0.00%; 0.0002: 70.5% / invalid JSON 0.00%; 0.0004: 71.0% / invalid JSON 0.00% | Ebenezer |
| 2026-11-30 | E9: do NOT adopt triage note | urgency 100.0 -> 100.0; drops >1pt in: ['tool_call_exact', 'conversation_success'] | Ebenezer |
