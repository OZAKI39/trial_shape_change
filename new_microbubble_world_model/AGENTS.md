# Development rules

1. The only authoritative development directory is `/home/lzy/projects/new_microbubble_experiment`.
2. Modify existing Python modules directly, using explicit imports. Do not create complete historical source copies or duplicate algorithms.
3. Use ordinary Git in this directory: inspect status and diff, stage specific reviewed files, then commit. Inspect the staged diff; do not use an unreviewed `git add -A`.
4. Do not create `github_sync_*`, `project_sync_*`, dated source mirrors, or export repositories for routine development.
5. Do not create temporary clones or Git worktrees for ordinary commit/push operations.
6. Do not push unless the user explicitly requests it. Confirm the intended destination from the session; a workflow example is not push authorization.
7. Do not rewrite history, force-push, delete remote content, reset hard, broadly clean, or prune unrecoverable Git objects without explicit authorization.
8. Do not proactively send commands to real cameras, AFGs, or PZTs. Offline/mock validation is the default. Observation is read-only; Start/Stop must never change instrument outputs. Do not replay archived status or requests into an active device mailbox.
9. Do not automatically modify Windows F-drive device programs, environments, drivers, services, firewall, or network configuration.
10. Do not automatically retrain AI models or download large weights. Preserve admission decisions, frozen train/validation/test splits, and failed candidates; the newest weight is not necessarily adopted.
11. Do not overwrite original videos, reviewed annotations, revisions, timestamps, PZT readbacks, masks, calibration records, or scientific results. Raw video and overlay video are distinct resources; Git is not a backup for ignored data.
12. Keep display smoothing separate from raw PIV measurements. Never replace original vectors with smoothed display values.
13. Keep files of uncertain purpose. Age, names, large size, or theoretical reproducibility are insufficient grounds for deletion.
14. Windows deployment needs explicit user approval of a concrete, reviewed change. Keep Windows device processes separate from WSL vision/annotation runtimes.
15. Large cleanup requires an exact path list, sizes, preservation evidence, and user approval before deletion. Recheck files, Git state, and active processes immediately before execution; skip changed or uncertain items. Do not force-remove registered worktrees or touch unrelated projects.

Use [the Git workflow](docs/GIT_WORKFLOW.md) and [data policy](docs/DATA_POLICY.md). Historical folders may remain as data stores or Git evidence; do not import their old Python source. External recordings, model data, Windows deployments, and drivers are allowed only through explicit configuration. Never assume an external backup exists.
