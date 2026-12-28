/* Minimal ARM Cortex-M3 startup vector table and reset handler for MPS2-AN385. */
  .syntax unified
  .cpu cortex-m3
  .thumb

  .section .isr_vector, "a", %progbits
  .global g_pfnVectors
g_pfnVectors:
  .word _estack
  .word Reset_Handler
  .word Default_Handler /* NMI */
  .word Default_Handler /* HardFault */
  .word Default_Handler /* MemManage */
  .word Default_Handler /* BusFault */
  .word Default_Handler /* UsageFault */
  .word 0
  .word 0
  .word 0
  .word 0
  .word Default_Handler /* SVC */
  .word Default_Handler /* DebugMon */
  .word 0
  .word Default_Handler /* PendSV */
  .word SysTick_Handler /* SysTick */

  .section .text.Reset_Handler, "ax", %progbits
  .global Reset_Handler
  .type Reset_Handler, %function
Reset_Handler:
  /* Copy .data from FLASH (_sidata) to RAM (_sdata.._edata) */
  ldr r0, =_sdata
  ldr r1, =_edata
  ldr r2, =_sidata
1:
  cmp r0, r1
  bcc 2f
  b 3f
2:
  ldr r3, [r2], #4
  str r3, [r0], #4
  b 1b

  /* Zero .bss (_sbss.._ebss) */
3:
  ldr r0, =_sbss
  ldr r1, =_ebss
  movs r2, #0
4:
  cmp r0, r1
  bcc 5f
  b 6f
5:
  str r2, [r0], #4
  b 4b

  /* Static constructors and main() */
6:
  bl __libc_init_array
  bl main
7:
  b 7b

  .section .text.Default_Handler, "ax", %progbits
  .global Default_Handler
  .type Default_Handler, %function
Default_Handler:
  b Default_Handler
