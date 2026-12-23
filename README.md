# EdiColor-Base

**Efficient Deep Image Colorization — Base (9.6M parameters)**

EdiColor-Base is the mid-sized model of the [EdiColor](https://github.com/saidoncesaid/EdiColor) family. It colorizes black-and-white photos and videos on CPU or NVIDIA CUDA using an EfficientNet-B2 encoder, dual learned memory banks, and global/local color palettes exported to a standalone **38.39 MB ONNX** graph (**9,603,415 parameters**, decode temperature `0.28`).

Chroma is predicted at `256 x 256` and combined with the full-resolution CIE L\* lightness of the input.

![Visitors on a rocky coast in Acadia National Park, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-coast.jpg)

## Quick start

Use Python 3.12+ with ONNX Runtime, NumPy, and OpenCV. For video, put `ffmpeg` and `ffprobe` on your `PATH` and use a build with the `libx264` encoder. Run these commands from the repository root.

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

### Enable the optimized pixel conversion

For faster pixel conversion, build the optional C++17 library once on the target machine:

```sh
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared -pthread pixels.cpp -o _pixels.so
```

Without `_pixels.so`, the scripts automatically use NumPy and OpenCV.

### Colorize a photo and a clip

The two FFmpeg commands extract the grayscale panels from the bundled examples. For your own media, substitute your input paths in the two Python commands.

```sh
mkdir -p output
ffmpeg -loglevel error -y -i assets/acadia-wildlife.jpg -vf 'crop=iw/3:ih-24:0:24,format=gray' -frames:v 1 -update 1 output/gray.png
ffmpeg -loglevel error -y -i assets/acadia-wildlife.mp4 -vf 'crop=iw/3:ih-24:0:24' -an -c:v libx264 -pix_fmt yuv420p output/gray.mp4
python colorize_image.py output/gray.png output/color.png
python colorize_video.py output/gray.mp4 output/color.mp4
```

For CUDA, pass `--device cuda`:

```sh
python colorize_image.py output/gray.png output/color-cuda.png --device cuda
python colorize_video.py output/gray.mp4 output/color-cuda.mp4 --device cuda
```

The video defaults are `--method gated --cut-detector structure`. The filter blends past color into regions with stable luminance and resets at detected cuts (`--method motion` aligns past chroma with optical flow; `--method raw` runs independent frames).

```sh
(cd model && sha256sum -c SHA256SUMS)
```

## Examples

Each comparison shows **Grayscale | EdiColor-Base | Original**.

### Live action

![A bird against a blue sky, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-wildlife.jpg)

![A dog walker in a Tokyo park, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/tokyo-dog-walker.jpg)

![Hikers on a hillside, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-hikers.jpg)

![A deer in a birch forest, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-deer.jpg)

![Pink granite under a blue sky, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-granite.jpg)

![A tree-lined road with parked cars, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-road.jpg)

![A mountain view with clouds, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/acadia-mountain-view.jpg)

![Rice fields seen from the air, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/thailand-rice-fields.jpg)

![A coral reef in turquoise water, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/coral-reef.jpg)

### Animation

![A girl holding a glowing creature, from Spring, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/spring-girl.jpg)

![A flying squirrel, from Big Buck Bunny, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/big-buck-bunny.jpg)

![A red-haired character in a meadow, from Cosmos Laundromat, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/cosmos-laundromat.jpg)

![A cliff above the sea, from Caminandes: Llamigos, shown in grayscale, with EdiColor-Base color, and in the original colors](assets/caminandes-cliff.jpg)

### Video

[Acadia wildlife clip](assets/acadia-wildlife.mp4) · [Spring animation clip](assets/spring.mp4) · [Media credits and licenses](docs/CREDITS.md)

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

### Speed

- **CPU photo (512 x 512, 4 threads, NumPy/OpenCV path):** **108.8 ms** median (measured on an Intel Core i5-12500H across 50 in-memory runs).

## ONNX interface

The packaged graph (`model/edicolor-base.onnx`) uses opset 17 with decode temperature `0.28`.

| Tensor | Type and shape | Contents |
| --- | --- | --- |
| `grey` | float32 `[N, 3, 256, 256]` | 3-channel sRGB grayscale derived from CIE L\* in `[0, 1]`. |
| `ab` | float32 `[N, 2, 256, 256]` | Predicted CIE a\* and b\* chroma channels in `[-128, 127]`. |

## Limitations

Color is inferred from visual context and can differ from the original, especially for inherently ambiguous objects such as clothing or props. Chroma is predicted at `256 x 256` and upsampled to the full input resolution.

## Attribution and license

EdiColor-Base uses an EfficientNet-B2 encoder and was trained with a blend of ground-truth color images and selective distillation from DDColor Large (Apache-2.0).

Kang et al., *DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders*, ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Kang_DDColor_Towards_Photo-Realistic_Image_Colorization_via_Dual_Decoders_ICCV_2023_paper.html) · [DDColor project](https://github.com/piddnad/DDColor)

The inference code and EdiColor-Base weights are released under the [Apache License 2.0](LICENSE). Example media carry the terms listed in the [media credits](docs/CREDITS.md).
