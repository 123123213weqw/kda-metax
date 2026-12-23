# Reusable MetaX C550 Hardware Atoms (`atoms/`)

Lightweight, zero-dependency C++ device headers capturing verified MetaX C550 (Wave64 / MACA) primitives:

- `arch.cuh`: Wave64 full mask (`0xffffffffffffffffULL`), HalfWave32/Wave64 warp reductions, and bounded spin-wait watchdog helper (`KDA_WATCHDOG_CHECK`).
- `kv_quant_atom.cuh`: BF16 bit conversions, symmetric INT4 SWAR 4-op unpack, and single-instruction `__builtin_mxc_byte_perm` INT8→BF16 exact conversion.
