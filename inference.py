"""ONNX Runtime inference and Lab color conversion for EdiColor-Base."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import pixels

MODEL = Path(__file__).resolve().parent / "model" / "edicolor-base.onnx"
INPUT_SIZE = 256


class OnnxPredictor:
    def __init__(self, path, device, threads):
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} is unavailable. Install onnxruntime-gpu for CUDA.")
        if device == "cuda":
            ort.preload_dlls()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        if device == "cuda":
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = [(provider, {"use_tf32": "0"})] if device == "cuda" else [provider]
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"ONNX Runtime could not initialize {provider}.")
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, inputs):
        return self.session.run(None, {self.input_name: inputs})[0]


def load_predictor(path, device, threads):
    cv2.setNumThreads(threads)
    return OnnxPredictor(path, device, threads)


class Colorizer:
    def __init__(self, predictor, internal_size=INPUT_SIZE):
        if internal_size != INPUT_SIZE:
            raise ValueError(f"EdiColor-Base uses a fixed {INPUT_SIZE}x{INPUT_SIZE} model input.")
        self.predictor = predictor
        self.internal_size = internal_size
        ramp = np.arange(256, dtype=np.uint8)[None, :]
        neutral_rgb = cv2.cvtColor(ramp, cv2.COLOR_GRAY2RGB)
        self.gray_to_lightness = cv2.extractChannel(cv2.cvtColor(neutral_rgb, cv2.COLOR_RGB2LAB), 0)
        l_star = np.arange(256, dtype=np.float32) * (100.0 / 255.0)
        yy = (l_star + 16.0) / 116.0
        linear = np.where(yy > 6.0 / 29.0, yy ** 3, 3.0 * (6.0 / 29.0) ** 2 * (yy - 4.0 / 29.0))
        srgb = np.where(linear > 0.0031308, 1.055 * np.power(np.maximum(linear, 0.0031308), 1.0 / 2.4) - 0.055,
                        12.92 * linear)
        self.lightness_to_srgb = np.clip(srgb, 0.0, 1.0).astype(np.float32)

    def prepare(self, frame):
        if frame.ndim == 2:
            lightness = cv2.LUT(frame, self.gray_to_lightness)
        else:
            lightness = cv2.extractChannel(cv2.cvtColor(frame, cv2.COLOR_RGB2LAB), 0)
        height, width = lightness.shape
        interpolation = cv2.INTER_AREA if min(height, width) > INPUT_SIZE else cv2.INTER_LINEAR
        small_l = cv2.resize(lightness, (INPUT_SIZE, INPUT_SIZE), interpolation=interpolation)
        gray = self.lightness_to_srgb[small_l]
        features = np.broadcast_to(gray, (1, 3, INPUT_SIZE, INPUT_SIZE)).copy()
        return features, lightness, (INPUT_SIZE, INPUT_SIZE)

    @staticmethod
    def render_lab(ab, lightness):
        if pixels.supported(lightness, ab) and lightness.dtype == np.uint8:
            return pixels.render(lightness, ab)
        height, width = lightness.shape
        if ab.shape[:2] != lightness.shape:
            ab = cv2.resize(ab, (width, height), interpolation=cv2.INTER_LINEAR)
        lab = np.empty((height, width, 3), dtype=np.float32)
        lab[..., 0] = (lightness.astype(np.float32) / 255.0) * 100.0
        lab[..., 1:] = ab
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return cv2.convertScaleAbs(rgb, alpha=255.0)

    def __call__(self, frame):
        features, lightness, _ = self.prepare(frame)
        prediction = self.predictor(features)
        return self.render_lab(prediction[0].transpose(1, 2, 0), lightness)
