/* qemu-system-riscv32 -M virt -bios none: RAM at 0x80000000, entry = first byte of .text */
OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY { RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 64M }
SECTIONS {
  .text : { *(.text.start) *(.text .text.*) } > RAM
  .rodata : ALIGN(4) { *(.srodata .srodata.*) *(.rodata .rodata.*) } > RAM
  .data : ALIGN(4) { *(.sdata .sdata.*) *(.data .data.*) } > RAM
  .bss (NOLOAD) : ALIGN(4) { _bss_start = .; *(.sbss .sbss.*) *(.bss .bss.*) *(COMMON) . = ALIGN(4); _bss_end = .; } > RAM
  .stack (NOLOAD) : ALIGN(16) { _stack_lo = .; . += 0x40000; _stack_top = .; } > RAM
}
