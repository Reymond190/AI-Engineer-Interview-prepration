## Leadership & Team Management

* **How do you delegate across junior and senior engineers?**
Give seniors ambiguous outcomes with clear constraints so they own the design. Give juniors well-scoped tasks with clear acceptance criteria and tighter feedback loops, expanding their ownership as they build confidence.
* **How do you handle an underperforming engineer or missed deadlines?**
Address it early and privately in a 1:1. Diagnose the root cause first—unclear specs, skill gap, hidden blockers, or burnout—then agree on a time-boxed recovery plan with concrete milestones.
* **How do you resolve technical disagreements on the team?**
Move the debate from opinions to data. Align on the target metrics (latency, cost, accuracy, maintainability), run a short time-boxed spike to test competing approaches, and commit once the call is made.
* **How do you maintain quality without becoming a review bottleneck?**
Automate the baseline (linting, unit tests, eval gates in CI/CD) and require brief design docs for major changes. Keep manual reviews focused on architecture, failure modes, and maintainability—not style nitpicks.
* **What is your balance between hands-on coding and leadership?**
Stay hands-on in high-leverage areas—core architecture, eval harnesses, and gnarly production issues—while delegating feature work so I multiply the team instead of competing with them for tickets.

---

## Technical Strategy & Architecture

* **Prompt engineering vs. RAG vs. fine-tuning—how do you choose?**
Start with prompting to validate value fast. Add RAG when the system needs fresh, private, or traceable knowledge. Fine-tune only for consistent style, strict formatting, or latency/cost optimization at scale—never to store changing facts.
* **Multi-agent system vs. deterministic workflow?**
Default to deterministic pipelines with targeted LLM calls; they are cheaper, faster, and easier to debug. Use autonomous agent loops only when tasks require dynamic planning across unpredictable paths, and always enforce step and token caps.
* **Open-weights (self-hosted) vs. frontier APIs?**
Use frontier APIs to ship quickly and establish an accuracy ceiling. Switch to self-hosted or smaller open-weights models when data residency requires it, or when traffic volume makes API spend exceed GPU hosting plus ops overhead.
* **How do you balance shipping fast with managing tech debt?**
Time-box prototypes with clear throwaway boundaries to prove business value. Once a feature moves to production, explicitly budget refactoring and eval hardening into the roadmap rather than letting debt silently slow the team down.

---

## Production AI, Evals & Risk

* **How do you ensure reliability before shipping a prompt or model change?**
Run every change through an automated evaluation harness on a golden dataset of real traffic and edge cases. Gate merges on both deterministic checks (schema, latency, PII) and LLM-as-a-judge scores against the production baseline.
* **How do you handle hallucinations, PII, and safety in production?**
Use layered defenses: PII redaction and input validation upfront, grounded retrieval with citations in the middle, and output guardrails plus confidence-based fallbacks (abstention or human handoff) at the end.
* **How do you monitor an AI system after launch?**
Track operational metrics (p95 latency, error rate, token cost per request) alongside quality signals (user feedback, fallback rates, retrieval hit rate, and periodic audits on sampled production logs).
* **How do you handle upstream LLM provider outages or degradation?**
Route calls through a model-agnostic gateway with strict timeouts and circuit breakers. Automatically fall back to a secondary provider or a simpler deterministic path so the product degrades gracefully instead of hard-failing.

---

## Stakeholders & Business Alignment

* **How do you push back on an unrealistic AI feature or timeline?**
Translate technical risk into business impact and offer scoped options: *"We can ship a reliable human-in-the-loop v1 in 2 weeks, or full automation with eval coverage in 6—rushing full automation risks silent errors for customers."*
* **How do you measure the ROI of an AI initiative?**
Tie model performance directly to business KPIs—hours saved, ticket deflection, SLA compliance, or cost per resolved task—measured net of inference and ongoing maintenance costs.
* **What if a stakeholder insists on GenAI when a simpler solution works better?**
Align on the business outcome first, then compare options on accuracy, cost, latency, and predictability. Show how a heuristic or classical ML model solves it faster and cheaper, reserving GenAI for where language reasoning actually moves the needle.