# translate.wgsl micro-op records (format 1)

`generate` writes these into `records` (binding 7, `R_WORDS` = 10568 u32) next to the WGSL
token stream, at the same decision points, so a host can build the same blocks without the
text (native JIT, step 3). The web only reads them in capture mode (`?capture&jit-records`).
They sit beside the op table in `out`: op `k` of the records is `out[4 + 5k ..]` (pc tag
`pc | block << 20`, then the 4-word micro-op from `uop_compile.wgsl`).

Fields are bit ranges `lo-hi`. "Slot entry" = 9 bits: bit 8 set means "from saved slot",
bits 0-7 the slot id (the `savedN` name).

## Header, words 0-7

| Word | Meaning |
| --- | --- |
| 0 | version (1) |
| 1 | ops (= `out[0]`; 0 unless this pass built a new pipeline) |
| 2 | blocks |
| 3 | selected slot (= `out[2]`; with ops 0 and selected != 0, find_pipeline reused a cached slot) |
| 4 | compact (`META+1 == 1`; also set when nothing was built) |
| 5 | cases in the dispatch switch |
| 6 | words in the preload pool |
| 7 | token stream end (= `out[1]`) |

## Ops, `R_OPS` = 8, 5 words per op (index = op table index)

- w0: state at the op's start: `length` 0-9, `cycles` 10-19, `count` 20-29 (what a side exit's
  `advance(length)`/`account()` use), bit 31 op is inside an inlined call.
- w1: decisions:
  - 0-2 flag write: 0 none, 1 kept (`alu_flags`/MUL), 2 removed, 3 replaced by carry `v<a`,
    4 by carry `a<b`, 5 by clearing carry (patched when a later op overwrites the flags).
  - 3-4 branch: 0 none, 1 exit if taken (`if(eval_cc)`), 2 hot target followed (`if(!eval_cc)`
    exits to the fall-through, then length jumps to the target), 3 joined forward branch
    (`}if(!eval_cc(..)){ {` ... closed later).
  - 5 the condition is read live from `uops[pc].x` (patched Jcc).
  - 6-7 segment guard: 0 none, 1 DS range (`s3>0x9000`, plus the ROM test on loads), 2 DS==SS.
  - 8 alignment/wrap guard on the effective address.
  - 9 `guard_push` emitted (compact only).
  - 10 the block ends at this op (`ended`).
  - 11 an inlined call follows: its guard comes right after this op (block word 4/5).
  - 12 a join closes after this op (`}else{blk_cyc-=..}`), amounts in w4.
  - 13 `include_arm` marked the branch's cold arm hot (informational).
  - 14-22 the third pop's entry (POP BP + RETF), as the w2 entries.
- w2: stack slots: first pushed slot id 0-7, pushes 8-9, pops 10-11, pop entries at 12-20
  and 21-29 (pop without a slot reads memory); a third pop's entry is in w1.
- w3: `stack_arg` entries for the word at +0 (0-8) and +2 (9-17); prefetched word: bit 24
  valid, `aheadN` id 18-23.
- w4: join close: `cycles - joinCost` 0-15, `count - joinCount` 16-31.

Everything else an op emits depends only on its micro-op, `compact` and `width8`
(`x & 0x40000000`), as in `standard()`/`rare()`.

## Blocks, `R_BLOCKS` = 3528, 8 words per block (index = block id = case label)

| Word | Meaning |
| --- | --- |
| 0 | first op 0-15, op count 16-31 |
| 1 | entry pc (linear) |
| 2 | predicted successor pc (`exitPc`, the pairing key); `repeat` = compact && entry == successor |
| 3 | final `length` 0-9, `cycles` 10-19, `count` 20-29, bit 30 ended (else `advance(length)`), bit 31 ends inside the inlined call |
| 4 | inlined call: bit 31 valid, op 0-9 (the CALL), `count` 10-19, `cycleLimit` 20-30 |
| 5 | inlined call target pc |
| 6 | join still open at the end: bit 31 valid, `joinAt` 0-9, `joinCost` 10-19, `joinCount` 20-29 |
| 7 | preload pool offset 0-15, preload count 16-31 (`aheadN = mem[(ss_base>>2) + word]`) |

## Cases, `R_CASES` = 9160, one word each, in switch order

Block `i` 0-9; bit 30 paired: `j` 10-19 is the paired block, emitted inside the same case (`case i, j`)
after `i`'s exit check. A block emitted as `j` gets no case of its own.

## Preload pool, `R_LOADS` = 9864

RAM word indexes, per block at its word-7 offset.

## Dumps

`test/capture_golden.mjs --records DIR` (web) and native `PCSHADER_JIT_RECORDS=DIR` both
write `[request, out[0 .. 4+5*704), records]` per generate pass.
