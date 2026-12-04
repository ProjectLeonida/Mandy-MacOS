# Local changes to the vendored `xma` crate

Upstream: omonkeyz/xbox-emulator commit 27122f7dfcceb9a899555362ee0dde2d530e033c, `crates/compat/xma`
(LGPL-2.1-or-later, a Rust port of FFmpeg's libavcodec/wmaprodec.c). `UPSTREAM.sha256` holds the hashes of the files
as fetched. Every file is unchanged except:

- `src/bits.rs`: `Bits::peek` kept its body as `peek_bytes` and gained `peek_word`, a single big-endian 64-bit load
  used when eight bytes are readable at the position and the request ends inside the stream (the same value by
  construction; `port/xma/rust` tests the two against each other). `set_fast_peek` selects it for the process
  (`GTA6RT_AUDIO_XMA_FAST`, off: `peek` is the upstream code).

- `src/wmapro.rs`: three methods appended to `impl WmaPro` (`state_len`, `export_state`, `import_state`) that read
  and write the inter-frame state (per channel: the overlap half of the output buffer and the previous block length).
  They are used by `port/xma` to carry decoder state between SHAPE XMA contexts the way the title copies a context's
  work buffer into the next one. No decoding code was changed.
