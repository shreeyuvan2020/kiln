`design/model.gguf` is a small LLaMA-style model in GGUF format (tensors in Q4_0, Q8_0 and F32). We want to know what it takes to hold its weights in on-chip SRAM on the open sky130A process, using the PDK's OpenRAM macro `sky130_sram_2kbyte_1rw1r_32x512_8` (2048 bytes; its size is the `SIZE` line of `libs.ref/sky130_sram_macros/lef/sky130_sram_2kbyte_1rw1r_32x512_8.lef` in the PDK under `~/.ciel`), on ChipFoundry's Caravel `user_project_wrapper`, whose user area is 2.92 mm x 3.52 mm.

Write `design/result.json` with:
- `weight_bytes`: the total size in bytes of all tensors, as stored in the file
- `bytes_per_token`: the bytes read to generate one token: every tensor except `token_embd.weight` in full, plus one row of `token_embd.weight` (its bytes divided by its vocabulary dimension); if there is no `output.weight` tensor, the output head reuses the embedding table and that table is read in full as well
- `macros_needed`: how many of those SRAM macros are needed to store `weight_bytes` (whole macros)
- `macro_area_mm2`: `macros_needed` times one macro's area, in mm2, rounded to 3 decimals
- `fits_user_area`: true if `macro_area_mm2` is at most 60% of the user area (the rest is for logic and routing)
- `tokens_per_s_external`: the ceiling on tokens per second if all weights are streamed from external memory at 0.2 GB/s (0.2e9 bytes/s divided by `bytes_per_token`), rounded to 1 decimal

Do not modify the model file. The numbers are checked against an independent computation from the file and the PDK.
