# nrc-vk-bench

A neural radiance cache (multi-resolution hash grid + SH(direction) + SH(normal)
→ 48-64-64-64-16 MLP → RGB) written as fully fused Vulkan compute kernels on
`VK_KHR_cooperative_matrix` FP16 MMAs, with a standalone benchmark and
convergence harness. It does not depend on, or change, anything else in larp.

| Kernel | What it does |
|---|---|
| `shaders/nrc_query.comp` | Inference. Each workgroup stages the fp16 weights into shared memory once, then every subgroup encodes 16 rows and runs all four layers. Activations only ever live in cooperative-matrix registers and a per-subgroup shared tile. Accumulation is fp16 when the device offers it, fp32 otherwise. |
| `shaders/nrc_train.comp` | One training step: forward, relative-L2 loss, backward, and the weight gradients `dW = Hᵀδ`, all inside one kernel. The gradients are reduced over the workgroup's rows in fp32 cooperative-matrix accumulators, and each subgroup owns a fixed set of dW tiles. Each workgroup writes one partial. Hash-grid gradients use fp32 atomics. |
| `shaders/nrc_adam.comp` | Adam over the MLP (summing the partials in a fixed order) and the hash grid (which it also clears). Master weights and moments are fp32, and it writes fp16 copies. |

`build.rs` compiles every variant with `glslangValidator --target-env vulkan1.3` (SPIR-V 1.6) and runs `spirv-val --target-env vulkan1.3` on each one. If either step fails, the build fails. The variants are:

- MMA tile 16 (16×16×16, the NVIDIA Tensor Core shape) or 8 (8×8×8, which is all Mesa lavapipe exposes).
- 4 or 2 subgroups per workgroup, picked to fit shared memory.
- fp16 or fp32 accumulation for the query kernel.

```
nrc-vk-bench info        # device, cooperative-matrix shapes, chosen variants
nrc-vk-bench selftest    # GPU kernels vs CPU reference, CPU backward vs finite differences
nrc-vk-bench converge    # online training on the dynamic synthetic city scene
nrc-vk-bench bench       # timestamps: 1920x1088 query, 128k query, train, Adam
```

Build: `cargo build --release`. For Windows, use `--target x86_64-pc-windows-gnu`. It needs glslangValidator and spirv-val on PATH, or set `GLSLANG_VALIDATOR` / `SPIRV_VAL`.
