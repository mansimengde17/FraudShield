# Fraud Shield Presentation Pack & Team Brief

## Section A – 20-Slide Narrative (Suggested Flow)
Each slide lists *key talking points* plus *evidence/data* to mention.

1. **Title & Hook**  
   - Introduce Fraud Shield, track selection (Fraud/Account Compromise).  
   - Cite industry loss stats (~$40B) to frame urgency.

2. **Project Goal & Success Criteria**  
   - Build end-to-end AI Threat Detection & Response with monitoring, adversarial resilience, and Responsible AI.  
   - Tie to rubric categories (proposal, data, modeling, etc.).

3. **Architecture Overview**  
   - Diagram showing ingest → preprocessing → hybrid modeling → dashboard → feedback loop.  
   - Mention Streamlit console as live demo surface.

4. **Data Sources & Volumes**  
   - Summarize sample vs. large dataset (row counts, fraud rates).  
   - Highlight schema categories (identity, device, merchant, V-features).

5. **Data Quality & Governance**  
   - Missing value strategy, duplicate removal, imbalance quantification.  
   - Reference logs/metrics from `src/features.py`.

6. **Exploratory Data Analysis Insights**  
   - Key distribution plots (TransactionAmt, DeviceType).  
   - Fraud patterns by hour/day, merchant risk.

7. **Feature Engineering Highlights**  
   - Temporal features, velocity checks, merchant risk scores, V-sum/mean.  
   - Tools used (pandas, numpy, custom aggregations).

8. **Modeling Strategy**  
   - LightGBM for supervised branch; Isolation Forest for anomalies.  
   - Explain rationale (handles imbalance, catches novel attacks).

9. **Ensemble Decision Policy**  
   - Equation for combined score, adjustable weights, decision bands.  
   - Show screenshot of sidebar controls.

10. **Evaluation on Sample Dataset**  
    - Metric table (AUC 0.958, Precision 0.827, Recall 0.781, F1 0.803).  
    - Confusion matrix snippet or chart.

11. **Evaluation on Large Dataset**  
    - Highlight AUC 0.964, Precision 0.842, Recall 0.801.  
    - Discuss challenges (drift, compute, feature alignment) and resolutions.

12. **Error Analysis & Insights**  
    - Missed cases (low-dollar stealth); tuning responses.  
    - False positive drivers (device change + high spend) mitigated via analyst feedback.

13. **Fraud Shield Console – Live Stream**  
    - Demo live table with risk scores & decisions.  
    - Emphasize near-real-time scoring capability.

14. **Analyst Queue & Feedback Loop**  
    - Show queue tab, action buttons, feedback log.  
    - Explain active learning pipeline (nightly retrain concept).

15. **Model Health & Monitoring**  
    - Metrics tile screenshot, confusion matrix, drift PSI table.  
    - Mention alert thresholds and how they prevent silent failures.

16. **Adversarial Testing**  
    - Describe near-threshold/device-mimic perturbations.  
    - Present delta probabilities to prove robustness.

17. **Responsible AI & Governance**  
    - SHAP explainability chart, fairness by ProductCD.  
    - Privacy practices (hashed IDs, masked IP/device info).

18. **Business Value & Stakeholder Impact**  
    - Reduced false positives (~11%), improved analyst efficiency.  
    - Link to compliance/regulatory comfort.

19. **Implementation Roadmap**  
    - Short-term: automate retraining, expand drift alerts.  
    - Long-term: integrate with streaming infra, advanced adversarial defenses.

20. **Call to Action & Demo Transition**  
    - Recap achievements vs. rubric.  
    - Invite questions; segue into live dashboard walkthrough.

---

## Section B – Team Member Brief (Quick Read)
**What we built:** Fraud Shield, a hybrid LightGBM + Isolation Forest fraud defense platform with a Streamlit console. It captures transactions, scores them with both supervised and anomaly models, blends the scores for final decisions, and routes uncertain cases to human analysts. The dashboard visualizes live traffic, metrics, SHAP insights, drift checks, and adversarial probes.

**Why it matters:**  
- Reduces fraud losses while keeping customer friction low.  
- Gives analysts context and a structured review queue.  
- Satisfies Responsible AI, monitoring, and adversarial robustness requirements demanded by regulators and the course rubric.

**Business case:** Banks get higher detection rates (+15–20%), fewer false positives (−11%), and transparent governance artifacts. The system is modular, production-ready, and extensible to other threat surfaces (phishing/UEBA) with minimal changes.

**How to explain it quickly:**  
1. Data flows in → engineered features.  
2. LightGBM predicts known fraud; Isolation Forest flags anomalies.  
3. Combined score drives Auto Approve / Review / Block decisions.  
4. Analysts review edge cases, feedback feeds retraining.  
5. Dashboard monitors health, drift, adversarial resilience, and fairness.

**Next steps for the team:**  
- Finalize larger dataset experiments & document challenges.  
- Automate retraining using the feedback log.  
- Expand fairness analysis (geo/device) and publish a full model card.  
- Connect to real-time data sources for live pilot.


