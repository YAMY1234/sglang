# M1 runtime and one-boot crossover

Source snapshot of r1210/tasks/m1-1boot. See package/README.md for the complete
layout, control contract, fake-grant and native dry commands, and documented
150-minute nine-node request. Nothing here submits a request automatically.

The configuration pins the GPU-tested engine revision separately from this
source snapshot commit. Operational paths refer to the task directory.
The engine source and transition tests are in python/sglang and
test/manual/m1_adapter/desk_m1_runtime.py.

Atrium e4baaa451c290b1506bcc110c30b9ce876b26ad6 remains read-only. The stager
archives its Git objects and verifies the reconstructed tree without editing
Atrium source. No numerical operations are changed by the engine switch.
