# Screenshots (proof of execution)

Add the screenshots taken in the CUDA lab here. **No screenshots have been
captured yet.** Suggested files (any image format is fine):

| File | What it must show |
|------|-------------------|
| `01_nvidia_smi.png` | `nvidia-smi` output: GPU model, driver and CUDA version |
| `02_build.png` | `make` finishing without errors (shows `nvcc` was used) |
| `03_tests.png` | `make test` and `bash tests/cli_tests.sh`, with pass counts |
| `04_run_summary.png` | The end of `./run.sh`: the *Batch Grayscale Summary* block (GPU name, images discovered/processed/failed, total pixels, GPU time, total time) |
| `05_run_progress.png` | The per-image `[ n/141] OK ...` lines scrolling through the run |
| `06_output_listing.png` | `ls output \| head` and `ls output \| wc -l` showing the `*_gray.tiff` files |
| `07_before_after.png` | One input image next to its `_gray.tiff` result |

Take every screenshot from the same terminal session that produced
`execution_log.txt`, with the host name / prompt visible.
