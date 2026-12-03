# Input images

This directory holds the input TIFF images. The images themselves are **not
committed** (about 146 MB, and USC-SIPI does not allow assuming they are free
to redistribute). Create them with:

```bash
bash scripts/download_dataset.sh images
```

That downloads three collections from the USC-SIPI Image Database
(<https://sipi.usc.edu/database/>), verifies their SHA-256 checksums and
copies the files here as `<collection>_<name>.tiff`:

| Collection | Files | Contents |
|------------|------:|----------|
| `aerials`  | 38 | Aerial photographs, mostly RGB, 512 to 2250 px square |
| `misc`     | 39 | Classic test images, RGB and gray, 256 to 1024 px square |
| `textures` | 64 | Texture images, gray, 512 px square |

Measured with Pillow on the downloaded files: **141 images, 80,691,044
pixels in total** (51 stored as RGB, 90 stored as single-channel gray;
14 of 256x256, 73 of 512x512, 53 of 1024x1024, 1 of 2250x2250).

Single-channel inputs are accepted: libtiff expands them to RGBA with
R = G = B, so converting them reproduces the same gray level.

**License / terms.** USC-SIPI states that the images are "intended for
research purposes" and that it "does not own the copyright of most of the
images". See <https://sipi.usc.edu/database/copyright.php>. They are used here
only for a coursework demonstration.

For a quick smoke test without any download, generate synthetic gradient
images (not photographs) instead:

```bash
python3 scripts/make_synthetic_dataset.py images 20 512 512
```
