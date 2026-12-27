# Robot Software Deployment Runbook

## Release Cadence

Robot software releases ship every two weeks on Tuesday mornings. Each release is tagged in version control, built by the continuous integration pipeline, and published to the internal artefact registry with a signed checksum.

## Staged Rollout

Deployments roll out in stages: first to two canary robots for 24 hours, then to 25 percent of the fleet, and finally to the full fleet. Any stage can be paused if error rates rise above the alert threshold.

## Rollback Procedure

To roll back, select the previous release in the deployment console and press redeploy. Robots download the earlier package, restart their services, and report the restored version to the fleet manager within ten minutes.

## Pre-Deployment Checks

Before deployment, verify that unit tests pass, the simulation suite completes without collisions, and the changelog is approved by the release manager. Deployments are blocked automatically if test coverage falls below 80 percent.

## Monitoring After Release

For the first 48 hours after a release, monitor task success rate, emergency stop counts, and CPU temperature on the release dashboard. Page the on-call engineer if task success drops more than two percentage points.

## Configuration Management

Robot configuration lives in version-controlled YAML files, one per robot model. Changes require peer review, and the deployment pipeline validates every configuration against the schema before rollout begins.
