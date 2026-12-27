# 02 · Hand-gesture recognition on an ESP32

*TinyML Gesture Recognition on an Arduino Nano ESP32*

> A temporal convolutional network (TCN) for hand-gesture recognition from 6-axis IMU data, quantized to INT8 with TensorFlow Lite for an ESP32-S3 microcontroller.

**Learning path: step 2 of 7** · [← 01 Measuring inference speed](../01-measuring-inference-speed) · [All projects](../../README.md) · [Next: 03 GPU INT8 with TensorRT →](../03-gpu-int8-quantization-with-tensorrt)

| You will learn | You need first |
|---|---|
| Time-series models (causal, dilated convolutions); focal loss; full-integer INT8 quantization; fitting a model into microcontroller memory (tensor arena) | Step 01 (measuring latency), basic Keras |

**Status:** ✅ Model trained and INT8 model exported (263 KB) · ⚠️ **the data pipeline treats each sensor-axis file as one sample, so the current accuracy does not measure what the project claims** (see *Known issues*) · ⏳ on-device run pending

## Current result (to be redone, see Known issues)

| Gesture | Precision | Recall | F1 |
|---|---|---|---|
| Clapping | 0.77 | 0.79 | 0.78 |
| Fist Making | 0.56 | 0.43 | 0.49 |
| Index Thumb Tap | 0.71 | 0.92 | 0.80 |
| Thumb Up | 0.77 | 0.38 | 0.51 |
| Wrist Extension | 0.53 | 0.75 | 0.62 |
| **Overall** | **0.67** (macro) | **0.65** (macro) | **0.64** (macro) · **accuracy 0.66** |

| | |
|---|---|
| Dataset | HGAG-DATA1: 43 subjects, 11 gestures × 50 repetitions, accelerometer + gyroscope; 5 gestures used |
| Model | 5 residual TCN blocks (64 filters, kernel 3, dilations 1–16), squeeze-and-excitation, focal loss |
| Parameters | 192 k (751 KB as float32) |
| Deployed model | full-integer INT8 TFLite (uint8 input/output), 263 KB, in `arduino/gesture_classifier/model.h` |
| Target | Arduino Nano ESP32 (ESP32-S3), TensorFlow Lite Micro |

## How it works
**TCN.** Each block has two 1D convolutions that are *causal* (output at time t sees only inputs ≤ t) and *dilated* (dilation d means taps d steps apart). With kernel 3, dilations 1, 2, 4, 8, 16 and two convolutions per block, the receptive field is

$$RF = 1 + 2\cdot(3-1)\cdot(1+2+4+8+16) = 125 \text{ timesteps}$$

from only 10 layers; without dilation it would need 62. Residual connections keep training stable; squeeze-and-excitation re-weights the 64 channels.

**Focal loss.** $FL = -\alpha (1-p_t)^\gamma \ln p_t$ with γ = 2: an easy example (p_t = 0.9) contributes 100× less loss than plain cross-entropy, so training focuses on hard examples.

**INT8 export.** A representative dataset (100 training samples) sets the activation scales; all weights and activations become int8, input and output uint8. 751 KB → 263 KB.

**On the board.** The sketch checks tensor shapes, handles int8/float I/O, uses a 160 KB tensor arena and prints the bytes used and the inference time.

## Known issues
1. **Each training sample is one sensor-axis file, not one gesture window.** The loader reads every CSV file as one sample. In HGAG-DATA1 each subject/gesture folder has six files (`accel_x_data.csv` … `gyro_z_data.csv`), so the model sees one axis at a time with shape 50 × 250. This matches the dataset count exactly: 43 subjects × 5 gestures × 6 axes = 1,290 samples. The model therefore never sees the six axes together, and the 50 rows (most likely the 50 repetitions) are treated as time.
2. **Random split, not subject-wise.** `train_test_split` mixes subjects, and the other five axis files of the same recording sit in the training set. The 66 % is probably optimistic.
3. **The test window does not match the model.** `gesture_sample.cpp` is 128 × 6, but the model input is 50 × 250. The sketch detects this and stops with a clear message.

**Fix (planned):** build one sample per repetition with shape (timesteps × 6 axes): 43 × 5 × 50 ≈ 10,750 windows; split by subject (e.g. 35 train / 8 test); retrain; compare float32 vs INT8 accuracy; export a real test window; measure latency and arena use on the board. First check one file with `print(pd.read_csv(path, header=None).shape)` to confirm the 50 × 250 layout.

## How to run
1. Open [`notebooks/gesture_tcn_training.ipynb`](notebooks/gesture_tcn_training.ipynb) in Colab, download HGAG-DATA1, run all cells. It trains, evaluates and writes `gesture_model_quant.tflite`.
2. Convert to a C array: `xxd -i gesture_model_quant.tflite > model.h`.
3. Open `arduino/gesture_classifier/gesture_classifier.ino` in the Arduino IDE (board: Arduino Nano ESP32, library: TensorFlow Lite Micro for ESP32), upload, and open the serial monitor at 115200.

## Layout
```
notebooks/gesture_tcn_training.ipynb      data loading, TCN training, evaluation, INT8 export
arduino/gesture_classifier/
    gesture_classifier.ino                inference sketch (shape checks, int8/float I/O, latency)
    model.h                               INT8 model as a C array
    gesture_sample.{h,cpp}                one test window (needs re-export)
    labels.h                              class names in training order
```

## Next steps
- [ ] Fix the data pipeline and the split (Known issues 1–2) and retrain
- [ ] Float32 vs INT8 accuracy on the same subject-wise test set
- [ ] On-device latency and arena use, measured with the method from step 01
- [ ] Static poses (Fist, Thumb Up) are weak: IMU sensors measure motion, not hand shape; try shorter windows and accelerometer-orientation features

---
[← 01 Measuring inference speed](../01-measuring-inference-speed) · [All projects](../../README.md) · [Next: 03 GPU INT8 with TensorRT →](../03-gpu-int8-quantization-with-tensorrt)
