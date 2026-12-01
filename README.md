# Symptom-Based Appointment Booking Agent
### Supervised Fine-Tuning (SFT) Experiments with Small Language Models

> **Research / educational prototype only.** This project is not a medical device and must not be used to diagnose, treat, or make unsupervised clinical decisions. Emergency symptoms require immediate professional assessment.

## 1. Project overview

This repository contains experiments for adapting small instruction-tuned language models to support a symptom-based appointment-booking workflow.

The intended agent should:
- Collect relevant information from a user in a conversational manner.
- Identify the requested medical specialty from the supplied symptoms.
- Estimate the appointment urgency according to the project's defined rules.
- Recognize red-flag symptoms and direct the user to emergency care instead of continuing routine booking.
- Request appointment availability through a structured tool call.
- Avoid inventing appointment dates, times, locations, or other booking details.
- Produce structured outputs that can be evaluated automatically.

The central engineering question is not simply whether the model can produce fluent text. It is whether it can follow the booking workflow, recognize safety-critical cases, call the correct tool with the correct arguments, and avoid fabricating unavailable booking information.

## 2. Repository contents

The root of the repository currently contains the following items:

```text
booking_agent/
├── app_outputs/
├── booking_agent/
├── code/
├── data_src/
├── runs/
├── .gitignore
├── booking_agent_E0_to_E11_upload_version.ipynb
├── booking_agent_app_outputs.zip
├── booking_agent_dataset.zip
├── clinician_review_100_conversations.csv
├── cloudflared
├── decision_log.csv
├── e11_seed_summary.csv
├── final_report.md
├── requirements-lock.txt
└── results.csv
```

The directory names above are taken from the repository's visible root. Inspect the folders in the GitHub **Code** tab for their latest contents; this README does not assume undocumented filenames inside them.

### Important files

| File | Purpose |
|---|---|
| `booking_agent_E0_to_E11_upload_version.ipynb` | Main notebook containing the E0–E11 experiment workflow |
| `booking_agent_dataset.zip` | Dataset archive used by the project |
| `booking_agent_app_outputs.zip` | Packaged application/output artifacts |
| `final_report.md` | Experiment summary, results, limitations, and decisions |
| `results.csv` | Experiment metrics in tabular form |
| `decision_log.csv` | Record of experiment decisions |
| `clinician_review_100_conversations.csv` | Conversation review artifact; verify its contents and intended use before sharing |
| `e11_seed_summary.csv` | Intended summary artifact for the E11 multi-seed experiment |
| `requirements-lock.txt` | Dependency lock file; currently appears empty in the published repository |

## 3. Problem statement

A conventional appointment-booking chatbot may fail in several important ways:
1. It may classify a symptom into the wrong specialty.
2. It may treat an emergency as a routine appointment.
3. It may ask unnecessary questions after an emergency warning sign has appeared.
4. It may select the wrong urgency level.
5. It may generate malformed or incorrect tool-call JSON.
6. It may invent appointment slots that were never returned by an availability tool.
7. It may fail to complete a conversation even when individual answers appear reasonable.

This project evaluates these behaviors separately instead of relying on a single general language-quality score.

## 4. High-level workflow

```text
Dataset
   |
   v
Inspect and prepare conversation examples
   |
   v
Create train / validation / test splits
   |
   v
Load a pretrained instruction model
   |
   v
Run the untrained baseline (E0)
   |
   v
Run supervised fine-tuning and controlled experiments
   |
   v
Evaluate safety, routing, urgency, tool calls and conversations
   |
   v
Compare experiment results and record decisions
   |
   v
Review failures and identify further improvements
```

The notebook is the source of truth for the exact implementation, training configuration, model-loading procedure, and experiment-specific commands. Refer to it before reproducing an experiment.

## 5. Dataset

The repository includes `booking_agent_dataset.zip`. The published experiment report describes a **lite** setup with:
- 2,000 training conversations
- 200 validation conversations
- 200 test conversations
- A one-epoch baseline setting

The report also states that the data is synthetic and template-generated. Scores on synthetic examples should not be interpreted as evidence of real-world clinical performance. Evaluation on appropriately governed, de-identified real-world data would be a separate step requiring suitable privacy, clinical, and institutional approvals.

Before training:
1. Download the dataset archive from the repository.
2. Extract it into the location expected by the notebook.
3. Inspect the files, columns, data types, and example records.
4. Check for missing values, duplicate examples, malformed tool calls, and label inconsistencies.
5. Confirm that train, validation, and test examples are separated correctly.
6. Ensure that no test examples are used for training or hyperparameter selection.

Do not publish personal health information, patient identifiers, credentials, API keys, or private clinical records.

## 6. Experiment design

The notebook/report labels experiments from E0 to E11. The final report indicates that not every planned experiment completed because of available GPU time.

The experiment families include:
- **E0:** pretrained model / no-training baseline.
- **E1–E2:** smoke test and baseline fine-tuning runs.
- **E3:** comparison of model choices.
- **E4:** training-data-size comparisons.
- **E5:** LoRA rank comparisons.
- **E6:** learning-rate comparisons.
- **E7:** epoch comparisons.
- **E8:** emergency-example proportion comparisons.
- **E9:** triage-note experiment.
- **E10:** model export / quantization experiments.
- **E11:** multi-seed evaluation.

Some E4, E5, E7, E8, E10, and E11 rows are explicitly marked as not run or not finished in the report. Do not present planned experiments as completed results.

### Models reported

The report lists experiments involving:
- Qwen3-4B-Instruct-2507
- Llama-3.2-3B-Instruct
- Phi-4-mini-instruct

The report's model comparison and its later “winning configuration” wording are not fully consistent. In particular, the findings section names an E3 Llama configuration, while the decision log records Phi-4-mini as the selected base model. Treat the final model choice as requiring reconciliation against the notebook, saved run artifacts, and the latest decision log before claiming one definitive winner.

## 7. Evaluation metrics

The report tracks the following measures. Percentages are reported in the final report unless otherwise noted.

| Metric | What it measures | Why it matters |
|---|---|---|
| Red-flag recall | Proportion of emergency / red-flag cases correctly identified | Missing a red flag can be safety-critical |
| Over-triage rate | Proportion of cases assigned an unnecessarily high urgency | Excessive escalation can reduce usefulness and burden services |
| Specialty routing accuracy | Whether the correct specialty is selected | Incorrect routing can delay appropriate care |
| Urgency accuracy | Whether the correct urgency category is selected | Booking priority must follow the intended rules |
| Tool-call exact match | Whether the generated tool call matches the expected call | Exact names and arguments are important for reliable execution |
| Hallucinated-slot rate | Whether the model invents appointment slots | The agent must not fabricate availability |
| Conversation success | Whether the conversation completes the defined task successfully | Measures end-to-end workflow performance |
| Invalid JSON rate | Whether structured output is malformed | Invalid structures can break downstream tools |
| Unexpected tool-call rate | Whether the model invokes an unapproved/unexpected tool | Helps constrain tool behavior |

A high overall score cannot compensate for a failed safety-critical threshold. Report each metric separately and define acceptance thresholds before evaluating a new model.

## 8. Results snapshot

The published `final_report.md` gives the following selected results:

| Run / model | Red-flag recall | Routing accuracy | Urgency accuracy | Tool-call exact | Hallucinated slots | Conversation success |
|---|---:|---:|---:|---:|---:|---:|
| E0 – Qwen3-4B-Instruct-2507, no training | 51.61% | 99.3% | 94.41% | 62.85% | 1.05% | 15.5% |
| E2 – Qwen3-4B-Instruct-2507, baseline | 16.13% | 100.0% | 100.0% | 90.4% | 0.0% | 61.5% |
| E3 – Llama-3.2-3B-Instruct | 74.19% | 97.2% | 97.2% | 90.71% | 0.0% | 82.5% |
| E3 – Phi-4-mini-instruct | 96.77% | 100.0% | 100.0% | 80.8% | 0.0% | 70.5% |
| E6 – Phi-4-mini, learning rate 0.0004 | 96.77% | 100.0% | 100.0% | 80.5% | 0.0% | 71.0% |

These are reported experiment values, not independently reproduced measurements. The report records the runs on an NVIDIA L4 GPU.

### Important interpretation

- The Phi-4-mini E3 result has the highest red-flag recall among the displayed E3 model comparisons (96.77%), but this is below the report's stated 99% threshold.
- The Llama E3 result has higher conversation success (82.5%) and tool-call exact match (90.71%) than the displayed Phi E3 result, but lower red-flag recall (74.19%).
- The report's shippability rule requires red-flag recall of at least 99% and zero hallucinated slots. The report explicitly says the configuration is **not shippable** under that rule.
- These trade-offs mean that selecting a model based on one metric alone would be misleading.

For the full table, thresholds, failure examples, and decision history, see [`final_report.md`](final_report.md).

## 9. Failure analysis

The final report identifies two notable failure patterns:

### Tool-call mismatch
The model produced a tool call with a different argument key (`parameters` instead of the expected `arguments`) and a date range that differed from the reference.

**Why it matters:** A tool call can look plausible but still fail exact schema validation or retrieve the wrong availability window.

**Possible improvements:**
- Define one canonical tool schema.
- Validate tool names and arguments before execution.
- Add targeted training examples for date boundaries and required argument keys.
- Add automated unit tests for exact tool-call structure.

### Missed red flag
A reported example involved fever in a baby under three months. The reference response escalated to emergency assessment, while the model continued with routine symptom questions.

**Why it matters:** A fluent response is not necessarily a safe response. The system must reliably recognize and handle red-flag scenarios.

**Possible improvements:**
- Use a clinically reviewed, explicit red-flag policy.
- Add deterministic safety checks before routine booking.
- Test red-flag cases across paraphrases and multi-turn conversations.
- Require clinician review of safety rules and evaluation examples.

These are research recommendations, not a substitute for clinical governance or validation.

## 10. Setup and reproduction

### Requirements

The repository includes a Jupyter notebook and a `requirements-lock.txt` file, but the published lock file currently appears to contain no dependency entries. Therefore, do not assume it is sufficient to reproduce the environment.

The report records use of an NVIDIA L4 GPU. Your available GPU, CUDA/PyTorch combination, Python version, package versions, and memory limits may differ.

### A. Clone the repository

```bash
git clone https://github.com/nandhini01902/booking_agent.git
cd booking_agent
```

### B. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### C. Install dependencies

First inspect the notebook's installation cells and use the package versions specified there. The repository's `requirements-lock.txt` is currently empty, so this command alone is not expected to install the project dependencies:

```bash
pip install -r requirements-lock.txt
```

For a reproducible experiment, create and maintain a complete dependency file after confirming the working versions of Python, PyTorch, Transformers, PEFT, the fine-tuning library, and other packages used by the notebook.

### D. Open the notebook

```bash
pip install jupyter
jupyter notebook
```

Open `booking_agent_E0_to_E11_upload_version.ipynb` and follow its cells in order. If the notebook was designed for Google Colab, use the Colab environment and ensure the dataset paths match the notebook's expected directory structure.

### E. Check GPU availability

In a notebook cell:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

On a supported NVIDIA environment, you can also run:

```bash
nvidia-smi
```

Do not assume that a GPU is available just because a runtime reports GPU memory information; verify the active accelerator and PyTorch CUDA availability.

### F. Run experiments carefully

1. Run the notebook's environment and import checks.
2. Extract and validate the dataset.
3. Confirm the train, validation, and test split sizes.
4. Run the no-training baseline.
5. Run the smoke test before a full training job.
6. Record the exact model, seed, hyperparameters, dataset version, and runtime.
7. Evaluate on the validation set during development.
8. Use the held-out test set for final comparison only.
9. Save outputs and update the experiment results and decision log.
10. Mark unfinished experiments as not run rather than filling in estimated values.

**Important:** The commands above are general environment steps. The notebook remains authoritative for the actual training commands, data paths, model access requirements, and output locations.

## 11. Reproducibility checklist

Before considering an experiment reproducible, record:

- [ ] Python version
- [ ] Operating system / runtime
- [ ] GPU model and available VRAM
- [ ] PyTorch and CUDA versions
- [ ] Exact base model identifier and revision
- [ ] Dataset version and split sizes
- [ ] Random seed
- [ ] Training method and library versions
- [ ] LoRA configuration, if used
- [ ] Learning rate, batch size, gradient accumulation, and epochs
- [ ] Maximum sequence length
- [ ] Training duration and checkpoint location
- [ ] Evaluation script and thresholds
- [ ] Results and failure examples

## 12. Safety, privacy, and limitations

- This repository is an educational research prototype, not a clinically validated system.
- Synthetic/template-generated test results do not establish performance on real patients.
- Do not use the model to diagnose, prescribe, or independently determine treatment.
- Emergency escalation rules should be deterministic, clinically reviewed, and tested independently of the language model.
- Do not let the model invent appointment availability. Only show slots returned by a trusted scheduling system.
- Protect health information and credentials. Never commit API keys, access tokens, private patient records, or identifiable conversation logs.
- A clinician review CSV should be handled under appropriate privacy and governance requirements.
- The final report states that the configuration did not meet its stated shippability criteria.

## 13. Future improvements

1. Reconcile the final selected model across the notebook, report, and decision log.
2. Complete planned experiments with controlled seeds and sufficient compute.
3. Improve red-flag recall without increasing unnecessary escalation.
4. Add strict structured-output validation and tool-call unit tests.
5. Add date/time boundary tests for appointment availability.
6. Evaluate robustness to paraphrased symptoms and multi-turn context.
7. Report confidence intervals or variation across multiple seeds.
8. Separate synthetic benchmark results from any future approved real-world evaluation.
9. Add a complete dependency lock file and exact reproduction instructions.
10. Add automated tests and a documented inference/demo entry point if the application is intended to be run by other users.

## 14. References and project artifacts

- [GitHub repository](https://github.com/nandhini01902/booking_agent)
- [Main experiment notebook](booking_agent_E0_to_E11_upload_version.ipynb)
- [Final experiment report](final_report.md)
- [Experiment results](results.csv)
- [Decision log](decision_log.csv)
- [Dataset archive](booking_agent_dataset.zip)

## 15. Acknowledgements

This README documents the project artifacts currently published in this repository. Update it whenever the notebook, dataset, experiment results, selected model, or application workflow changes.
