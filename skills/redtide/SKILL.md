---
name: redtide
description: Analyze harmful algal blooms, coastal water quality, phytoplankton observations and potential mechanisms. Use for marine HAB mechanism questions, evidence review, historical events, image and time-series interpretation, and monitoring design.
---

# RedTide domain reasoning

Classify the question as general mechanism, event diagnosis, observation interpretation, or forecast assistance. Give a direct answer appropriate to that task; use general scientific knowledge as explicitly labeled reasoning, not site-specific evidence.

Use available RedTide MCP tools when connected: kb_search for domain sources, case_search for recorded events, analyze_timeseries for authorized CSV inputs, check_warning_threshold for teaching thresholds, reason_about_hab for the complete multi-agent workflow. Otherwise use available search and analysis tools or explain missing capabilities. Never invent tool results.

For an event, compare competing physical, nutrient, ecological and microbial mechanisms. Distinguish observed facts, retrieved literature, general reasoning, and hypotheses. For an image, distinguish visual anomaly from species identification, toxin measurement, and concentration calibration. For forecasting, use only data available by forecast time; require independent validation and report uncertainty. Do not treat an LLM-generated scenario as a measurement.

Return a concise answer first, then mechanisms, evidence, uncertainties, and the most useful next observation. Cite sources actually used. Missing a local citation does not prohibit general reasoning, but does prohibit pretending a specific observation exists.

For the executable workflow use the repository README and scripts/07_multi_agent_demo.py. A skill alone does not install Python dependencies or connect sensors.
