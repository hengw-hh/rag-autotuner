# SEV-1 Production Incident Command & Communication SOP

## Classification Criteria
A SEV-1 incident is declared when customer-facing checkout, authentication, or core API availability drops below 99.0% for more than 5 minutes, or when active data corruption / security breach is suspected.

## Escalation SLA & Role Matrix
| Role | Assignment SLA | Primary Responsibility | Update Cadence | Escalation Target |
| --- | --- | --- | --- | --- |
| Incident Commander (IC) | <= 5 min | Coordinates war room, owns go/no-go mitigation calls | Every 15 min | VP Engineering |
| Communications Lead | <= 10 min | Updates external Statuspage & executive Slack `#exec-alerts` | Every 20 min | Head of Support |
| Technical Lead (TL) | <= 5 min | Leads root-cause triage and delegates subsystem checks | Continuous | Principal SRE |
| Scribe | <= 15 min | Logs timeline timestamps, action items, and metric snapshots | Real-time | IC |

## Incident Lifecycle Steps
Step 1: Trigger PagerDuty SEV-1 escalation policy (`pd-sev1-global`) and open a dedicated Slack channel `#inc-YYYYMMDD-shortslug` plus Zoom war room bridge.
Step 2: Incident Commander confirms role assignments within 5 minutes and establishes a single hypothesis board to prevent duplicated debugging.
Step 3: Prioritize customer mitigation (rollback, traffic drain, feature-flag kill switch) ahead of deep root-cause forensics.
Step 4: Publish the initial external Statuspage notice within 15 minutes of declaration, even if root cause is still under investigation.
Step 5 (Resolution & Postmortem): After 30 minutes of clean SLO recovery, mark incident `Monitoring` then `Resolved`, and schedule a blameless COE (Correction of Error) postmortem within 48 business hours with mandatory 5-Whys and owner-assigned preventive Jira actions due within 14 days.
