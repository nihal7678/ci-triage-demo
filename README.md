# Cost-Aware Triage of Failed CI Jobs on GitHub Actions

When a CI job fails, teams often just hit "re-run" and hope it passes. Sometimes the failure is transient (a network blip, a flaky test) and a re-run fixes it. Sometimes it is a real bug, and the re-run wastes compute time.

This project predicts whether a failed GitHub Actions job is likely transient, and uses that prediction with the job's cost to decide whether a re-run is worth it.

## What's in here

- **Dataset**: 3,222 failed jobs from 25 open-source projects, collected through the GitHub API. Each failure is labelled transient or real based on what happened when it was re-run. Features are built so that no information from after the failure leaks into training.
- **Model**: Logistic regression with Platt calibration, so the output is a usable probability that the failure is transient.
- **Re-run policy**: A cost-aware rule that re-runs a job only when the expected benefit is greater than the cost.
- **Service**: A FastAPI service and a GitHub Action prototype that calls it.

## Results

All results are measured on projects the model never saw during training, with confidence intervals bootstrapped by project.

| Metric | Result |
|---|---|
| PR-AUC | 0.38 (random baseline: 0.25) |
| Cost saved vs. always re-running | 38% (95% CI: 9–65%) |
| Median API latency | 31 ms |
| Triage runs on demo repo | 8 / 8 succeeded |

**Honest note:** most of the cost saving comes from job length (skipping long, expensive re-runs), not from the model's predictions. The model helps, but the cost-aware rule does most of the work.

## Safety

The GitHub Action is built to avoid doing damage:

- **Dry-run by default.** It reports what it would do and only re-runs jobs when that is turned on explicitly.
- **No re-run loops.** A job that was already re-run is never re-run again.

## Tech stack

Python, scikit-learn, FastAPI, GitHub Actions

## Getting started

```bash
git clone https://github.com/nihal7678/<ci-triage-demo>.git
cd <ci-triage-demo>
pip install -r requirements.txt
```

Run the API:

```bash
uvicorn <module>:app --reload
```

## Status

This is a research prototype. A more detailed README with setup steps, data collection, and evaluation details is coming.
