# Software Incident Response Guide

## Severity Levels

Incidents are classified from severity one, a full fleet outage, to severity four, a minor defect with a workaround. Severity one and two incidents page the on-call engineer immediately, day or night.

## On-Call Duties

The on-call engineer acknowledges a page within 15 minutes and posts an initial status update within 30 minutes. If the incident is not understood within one hour, escalate to the engineering manager.

## Communication

During a major incident, post updates to the incident channel every 30 minutes even if there is no progress. Customer-facing updates are approved by the incident commander before publication.

## Post-Incident Review

Every severity one or two incident gets a blameless post-incident review within five working days. The review documents the timeline, root cause, and corrective actions with owners and due dates.

## Rollback Authority

The on-call engineer may roll back any deployment without additional approval when customer impact is suspected. Rolling back first and investigating second is the expected default during outages.

## Incident Commander

For severity one incidents, an incident commander coordinates responders, owns external communication, and decides when the incident is resolved. The commander role rotates among senior engineers.
