# EdiColor-Base

**Efficient Deep Image Colorization — Base (9.6M parameters)**

EdiColor-Base is the mid-sized model of the [EdiColor](https://github.com/saidoncesaid/EdiColor) family. It colorizes black-and-white photos and videos on CPU or NVIDIA CUDA using an EfficientNet-B2 encoder, dual learned memory banks, and global/local color palettes exported to a standalone **38.39 MB ONNX** graph (**9,603,415 parameters**, decode temperature `0.28`).

Chroma is predicted at `256 x 256` and combined with the full-resolution CIE L\* lightness of the input.

## Quick start

Use Python 3.12+ with ONNX Runtime, NumPy, and OpenCV. For video, make sure `ffmpeg` and `ffprobe` (with `libx264`) are on your `PATH`.

### CPU installation

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### CUDA installation

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install 'onnxruntime-gpu[cuda,cudnn]==1.23.2' 'numpy>=1.26,<3' 'opencv-python>=4.12,<5'
```

### Optional C++17 pixel conversion

```sh
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared -pthread pixels.cpp -o _pixels.so
```

Without `_pixels.so`, the scripts automatically fall back to NumPy and OpenCV.

### Verify checksum and run

```sh
(cd model && sha256sum -c SHA256SUMS)
python colorize_image.py input.jpg output.png
python colorize_video.py input.mp4 output.mp4
```

Pass `--device cuda` to run on NVIDIA GPUs. For video, `--method gated` (default) reduces temporal flicker and resets at detected scene cuts (`--method motion` uses optical flow, `--method raw` runs independent frames).

## Results

### 200-photo validation benchmark (`galeri200`, 256 x 256)

| Metric | EdiColor-Base (9.6M, T=0.28) | DDColor Tiny (55M) |
| --- | ---: | ---: |
| Parameters | **9.6M** | 55M |
| ΔE76 ↓ | **13.01** | 15.57 |
| Spots ↓ | **2.92%** | 6.16% |
| Correct vivid color ↑ | 42.86% | 46.30% |
| Blue correct ↑ | 44.01% | 50.00% |

### 2,000-photo validation benchmark (`pakk-c`, T=0.38 checkpoint)

| Metric | EdiColor-Base (9.6M) | DDColor Tiny (55M) |
| --- | ---: | ---: |
| ΔE76 ↓ | **13.31** | 14.65 |
| Correct vivid color ↑ | **51.06%** | 50.32% |
| Spots ↓ | **3.24%** | 4.08% |
| Green correct ↑ | **55.96%** | 51.57% |
| Blue correct ↑ | 50.15% | 53.21% |

- **ΔE76** is mean per-pixel Euclidean error in CIE a\*/b\*.
- **Correct vivid color** is the share of pixels with reference C\* > 40 predicted with C\* > 30 and within 30° of the reference hue.
- **Spots** are the share of neutral pixels (reference C\* < 10) predicted with C\* > 30.

## ONNX interface

The packaged graph (`model/edicolor-base.onnx`) uses opset 17 with decode temperature `0.28`.

| Tensor | Type and shape | Contents |
| --- | --- | --- |
| `grey` | float32 `[N, 3, 256, 256]` | 3-channel sRGB grayscale derived from CIE L\* in `[0, 1]`. |
| `ab` | float32 `[N, 2, 256, 256]` | Predicted CIE a\* and b\* chroma channels in `[-128, 127]`. |

## Attribution and license

EdiColor-Base uses an EfficientNet-B2 encoder and was trained with a blend of ground-truth color images and selective distillation from DDColor Large (Apache-2.0).

Kang et al., *DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders*, ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Kang_DDColor_Towards_Photo-Realistic_Image_Colorization_via_Dual_Decoders_ICCV_2023_paper.html) · [DDColor project](https://github.com/piddnad/DDColor)

The inference code and EdiColor-Base weights are released under the [Apache License 2.0](LICENSE).
