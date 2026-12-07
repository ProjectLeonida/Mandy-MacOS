# r55-deadlock: CB_ABORT_MS aborts with a first encoder of the frame's G-buffer/lighting command buffer

Offline study of run logs (cp-base2, cs-f1, cs-k1, nz-fstats1, and the other abort shapes). No game run. M = read
from a log or the code, I = inferred.

## Wait chain (cp-base2, same shape in cs-f1, cs-k1, nz-fstats1)

- M: the aborted command buffer (direct queue, the frame's first big one: a pass, a compute run, rect-list draws
  with an indirect pre-pass) is the oldest live command buffer of its queue, not held by the commit gate, so every
  event wait it encoded was met at close (`CommitGate::unmet` false). It "has run" 1.5 s then 2.0 s with 82..171
  command buffers behind it on the same queue.
- M: every held command buffer of the same report waits for an event at value N+1 while the event is at N. The
  events are the queues' progress/written fences; the signal of N+1 is a `signal()` command buffer (it waits on the
  queue's own timeline, i.e. behind everything before it) or a wait_value gate. All of them sit behind the aborted
  one or wait for something that does.
- M: the wait_value gate command buffers ("wait_value gate value 1 (at 0)") are the upscale stage's: the gate event
  is signalled by the pump only after `done[slot]` is stored, which needs `gate[slot]` written by a blit in the
  command buffer before the wait, which is behind the aborted one. They are dependents, not the cause.
- M: no held command buffer sits ahead of the aborted one on its queue, and the held ones are queued behind it in
  enqueue order. The graph of held command buffers is acyclic: each one's producer is a later command buffer of
  another queue or the same chain. I found no encodeWaitForEvent that bypasses the gate (begin_command_buffer waits,
  signal()'s and split_after_completion's waits on the queue's own timeline, the wait_value gate).
- M: cs-f1/cs-k1/pfix-a/fcpu-c also show the four compute queues' heads (e.g. compute x90, x35, x14, x7 runs) over
  budget at the same moment, committed, not held.
- M: pfix-a and fcpu-c: the upscale gate after frame 2 took 2826 ms and 2269 ms, and the run went on, so the work
  before the gate can take over 2 s and complete; STATUS round 13 item 3 measured the same command buffer
  exceeding 2 s at world entry.
- M: GTA6RT_METAL_CB_ABORT_MS=2000 is shorter than the d3d12_xs gate cap (GTA6RT_METAL_WAIT_WRITER, 3000 ms) and
  than the earlier old-binary completions at 2.8-3.5 s, so the abort can end a run that would have recovered.
- I: the aborted command buffer is not blocked on a GPU event. Either it is slow on the GPU (cold pipelines, world
  entry), or Metal has not scheduled it (residency/wiring under memory pressure: cp-base2 shows free 160 MiB, wired
  9.7 GiB, swap in use; driver work at first use), or the compute heads and it livelock in shaders that spin on
  values another queue writes (starving the producer). The existing timer cannot tell these apart.

## Defect

`InFlight::watch` (metal/src/mtl_queue.mm) counts from commit or the previous completion to now and aborts. It
does not know whether Metal ever scheduled the command buffer. macOS's watchdog counts GPU execution, so time spent
committed-but-unscheduled (queue behind others, residency, driver) is not at risk, and a kill there is a false
positive; time spent scheduled-and-running is what the watchdog sees. Nothing logged which case a run was in, and
no held command buffer's wait named its producer.

## Change (branch r55-deadlock)

- `addScheduledHandler` on every command buffer stamps `scheduled_ns` in `InFlight`.
- `GTA6RT_METAL_CB_ABORT_SCHEDULED=1` (opt-in): the abort timer counts from `max(scheduled, previous completion)`;
  a command buffer Metal never scheduled aborts only after `GTA6RT_METAL_CB_ABORT_UNSCHEDULED_MS` (default 10000).
  Default behaviour is unchanged.
- Always on (log only): the 1500 ms and abort lines get a second line `command buffer N: scheduled X ms ago | not
  scheduled by Metal yet | never scheduled, D live on its queue, H held on the CPU`; every held-command-buffer line
  names each unmet event's producer: `<- <queue> CB <serial> (held on the CPU | committed, not scheduled |
  committed, scheduled | completed)` or `no command buffer signals it`.

## What a run must show

Run with GTA6RT_METAL_CB_ABORT_MS=2000 and GTA6RT_METAL_CB_ABORT_SCHEDULED=1, many runs (the bug is about 1 in 30).
- "scheduled N ms ago" with N close to the abort time on the head and compute heads still running: the GPU is
  executing (slow or spinning shader); the next step is GTA6RT_METAL_DISPATCH_TIMING on that pass or a livelock hunt.
- "never scheduled" / "not scheduled by Metal yet": Metal did not hand it to the GPU; look at residency commit time
  and memory pressure (wired, compressor) at that moment; the aborted run would have survived with the default off.
- Held lines whose producer chain ends at the head: confirms the fan-in. A producer chain that loops back to a held
  command buffer would be the cycle (not seen so far).
