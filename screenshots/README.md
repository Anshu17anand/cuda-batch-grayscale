# Screenshots (proof of execution)

All screenshots were taken in a Google Colab notebook on a Tesla T4
(2026-12-03). They correspond to the raw logs `execution_log.txt` and
`execution_log_no_verify.txt` in the repository root.

| File | What it shows |
|------|---------------|
| `01_nvidia_smi_tesla_t4.png` | `nvidia-smi`: Tesla T4, driver 580.82.07, CUDA 13.0 |
| `02_run_summary_with_verify.png` | Summary of `run.sh --with-tests` (141 discovered / 141 processed / 0 failed, 80,691,044 pixels, GPU and total time, verification) |
| `03_log_written_and_second_run_header.png` | End of the first run ("Log written to execution_log.txt") and start of the no-verify run (GPU table) |
| `04_run_summary_no_verify.png` | Summary of `run.sh --no-verify` |
| `05_block_size_benchmark.png` | `scripts/benchmark_threads.sh images 3` output (also in `results/`) |
| `06_before_after_aerials_2.1.01.png` | Input image (left) and its `_gray.tiff` result (right) |

The test results (92 host checks, 213 GPU checks, 39 CLI tests) are in the
`execution_log.txt` text rather than in a screenshot.
