# iter31r nine-node preparation

This is the versioned source snapshot of the installed task at
`/home/yangminl/Documents/Projects/current/kimi31pro-atrium-maxtput/r1210/tasks/n9prep`.
Operational entry points run from that installed directory; lander paths are
relative to its location. Restore these sources there before running the lander.
The external at-grant configuration is `r1210/9n-config.json`, deliberately not
frozen here: the lead can add indexer selections before the single request lands.

`lander/config.py` validates exact fields plus crossover relationships.
`lander/9n-config.schema.json` documents structural constraints.
`lander/land.py` collects the existing detached request, snapshots the config,
expands grant.node with scontrol, and materializes and launches the native AK
package. It never allocates, releases, or cancels a holder.
`request_once.sh` has an exclusive marker: do not remove it or resubmit.

See package/README.md for native AK integration, accuracy/README.md for the
served-output rules and measurement reader, and ../sparse_mla_h8/R1210-CONTROL.md
for runtime dispatch. Runtime engine code was validated on Rubin commit
76a5a751f26c2a452a2f793029a8f6c6c24193ce; this snapshot adds no engine change.
Result and evidence remain in the task directory, not in this source snapshot.
