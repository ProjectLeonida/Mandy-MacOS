# r56-progress: GTA6RT_METAL_CB_PROGRESS names the encoder a slow command buffer is stuck in

Branch r56-progress, on r55-deadlock. Code only; no run yet. The 1-in-24 abort (CB_ABORT_MS 2000, "scheduled ~1978 ms
ago") lists a command buffer's encoders but not which one is running. This opt-in diagnostic tells.

## How progress is recorded

- `GTA6RT_METAL_CB_PROGRESS=1` (off by default; needs GTA6RT_METAL_ENCODER_STATUS on, its default, and the in-flight
  watch on, i.e. GTA6RT_METAL_CB_BUDGET_MS > 0 or GTA6RT_METAL_CB_ABORT_MS set).
- Each MetalQueue lazily makes one extra MTLSharedEvent (the progress event). Each command buffer built by the encoder
  gets a base `hint << 12` (hint counts command buffers per queue, in encoding order, which is queue order because
  execute() holds the submit lock). After each encoder ends (`endEncoding`, no encoder open) the command buffer encodes
  `encodeSignalEvent(progress, base + n)`, n = encoders finished so far (1-based, up to 4095 per command buffer).
- The command buffer also keeps the text of each encoder (the existing `eN kind xK first .. last` label plus, for render
  encoders, ` | targets c0 WxH fmtF mipM label d0 ...`) in a `CbProgress` handed to `InFlight`.

## How it is read

The watch thread (50 ms tick, already there) reads `progress.signaledValue` for each queue's head command buffer. A
change is stamped, so "running for >= X ms" is the time since the last change (or since the command buffer could start
or was scheduled, if it never changed), to the 50 ms poll. No CPU wait, no listener, no extra command buffer.
Decoding: value group == this command buffer's group: finished = value & 4095, first unfinished = that index; group
below: none finished yet; group above: the event is past it (out-of-order submission), said as such.
Encoders that are not labelled (the one-thread timestamp encoder, encode_invalid_resource) are not counted; a stall in
one is attributed to the next counted encoder. Command buffers not built by the encoder (fence signal, present) say so.

## Log lines to grep

`grep "command buffer [0-9]* progress"`:

- `command buffer N progress at the budget warning: [queue] K of M encoders finished; first not finished is encoder K, running for >= X ms (poll 50 ms): <label>; last finished: <label>` (right after the 1500 ms line pair)
- `command buffer N progress at the abort: ...` same format (before the "has run ... ending the process" line)
- `command buffer N progress of another queue's head at the abort: ...` one per other queue whose head has marks
- variants: `all M encoders finished ... in its tail`, `the progress event (V) is past this command buffer`, `not scheduled by Metal yet: no encoder has started`, `no progress marks (not built from encoders ...)`
- once per queue at first use: `GTA6RT_METAL_CB_PROGRESS: queue <label> signals a progress event after each encoder (nothing waits on it)`

## Cost

- Off: one static bool test per command buffer (begin_progress returns null); nothing else changes.
- On: one MTLSharedEvent per queue; one encodeSignalEvent per encoder; one signaledValue read per live queue head per
  50 ms; a string copy per encoder. Assumption to confirm on the first run: Metal signals the event after all earlier
  work of the command buffer completes, so the signals may serialize encoders that would otherwise overlap on the GPU.
  That can change timing of the very bug being hunted; compare abort rates with and without.

## Why it cannot deadlock

The progress event is only ever signalled: no encodeWaitForEvent, no waitUntilSignaledValue, no listener and no
CommitGate entry refer to it, and it is not in `signals` or the timeline. A command buffer can only wait on events
others signal; nothing waits on this one, so it adds no edge to the wait graph. Signals are encoded between encoders
(after endEncoding, before the next encoder opens), never inside one. A failed command buffer skips its remaining
signals; no repair is needed since nothing depends on the value.

## What a run should show

Run with GTA6RT_METAL_CB_PROGRESS=1 GTA6RT_METAL_CB_ABORT_MS=2000 (and ABORT_SCHEDULED=1 if desired), many runs.
The abort's progress line names the stuck encoder and its pipelines; the other-queue lines show whether the compute
heads are also inside one encoder.
