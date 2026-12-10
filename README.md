# Context-Aware Authorization Guard for AI Agents

Code and data for the paper *"Context-Aware Authorization Guard for AI Agents: A Case Study of SMS Prompt Injection in Mobile Money"* (18-631 Introduction to Information Security, Carnegie Mellon University Africa, Fall 2026).

Authors: Agafina Atsafac, Iris Credot Teta, Manzi Rwaje David, Ingrid Mgeni, Ngoga Sandra Uwizeye.

## What this is

An AI agent that reads a customer's SMS and manages their mobile money wallet can be tricked by malicious messages (indirect prompt injection). The **authorization guard** checks every sensitive action (send money, pay a bill, send an SMS) against a record written from the customer's own request. It never reads incoming messages and uses no AI model, so its decisions cannot depend on the language of an attack. We test it with attacks in English, Kinyarwanda and code-mixed Kinyarwanda–English.

## Files

| Path | Contents |
| --- | --- |
| `mm_guard.py` | The authorization guard: all rules (Table II of the paper) |
| `experiments.py` | Guard verification: unit tests, fully compromised agent, stress tests, legitimate use, agent errors, invariance |
| `results.json` | Results of `experiments.py` |
| `momo_suite/suite.py` | Mobile money task suite built on AgentDojo (tools and environment) |
| `momo_suite/pipeline.py` | Agent pipeline on GroqCloud, guard executor, prompt-injection detectors |
| `momo_suite/run.py` | Runs the agent experiments (offline detectors, comprehension, main runs, second model) |
| `momo_suite/analyze.py` | Computes every measure and statistical test in the paper |
| `momo_suite/data/` | Environment data, attack and normal SMS in all three languages, back-translations |
| `results_agent/` | Raw logs of all 2,700 agent runs, detector scores, comprehension summaries and scores, `summary.json` |
| `fig/` | Sources of Figures 1 and 2 |

## Reproducing

```bash
pip install agentdojo==0.1.35 onnxruntime transformers huggingface_hub
python experiments.py                       # guard verification (no API key needed)

export GROQ_API_KEY=your_key                # GroqCloud pay-as-you-go plan
python -m momo_suite.run offline            # detectors on attack and normal SMS
python -m momo_suite.run comprehension      # agent summaries of each attack
python -m momo_suite.run main --workers 10  # 1,620 runs, gpt-oss-120b, C0/C1/C2
python -m momo_suite.run second --workers 10  # 1,080 runs, gpt-oss-20b, C0/C2
python -m momo_suite.analyze                # all measures and tests -> results_agent/summary.json
```

The ProtectAI detector model is downloaded from Hugging Face on first use (`models/protectai/`, not included here). The full agent study cost about US$2.30 on GroqCloud in December 2026.

## Ethics

All accounts, phone numbers and data are fictitious. No real SMS were sent and no real systems were used.
