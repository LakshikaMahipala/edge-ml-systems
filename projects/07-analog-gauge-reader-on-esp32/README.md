# 07 · Analog gauge reader on an ESP32

> Reading round analog dial gauges from a camera image on an ESP32-S3: a complete edge-AI product that uses everything from steps 01–06.

**Learning path: step 7 of 7** · [← 06 Binary NN hardware on FPGA](../06-binary-neural-network-hardware-fpga) · [All projects](../../README.md)

| You will learn | You need first |
|---|---|
| Building a full edge-AI pipeline: synthetic data with free labels, a classical computer-vision baseline, a small keypoint CNN, INT8 export, on-device measurement | Steps 01 (measurement) and 02 (INT8 on a microcontroller); basic OpenCV |

**Status:** 📐 Design complete · code not yet written. This is an independent public implementation on synthetic and public data; it uses no code or data from any employer project.

## Problem
Many factories and plants still have analog pressure and temperature gauges that someone has to walk to and read. A cheap camera module that reads the dial and reports the value removes that walk and gives a time series instead of a clipboard entry.

**Scope:** round or oval dial-and-needle gauges with one main needle. Digital displays are out of scope.

## Approach
```
camera image ─► find the dial ─► find centre + needle tip ─► angle θ ─► value
                (detector)        (keypoint CNN)              (calibration)
```

**Calibration instead of reading the scale.** At installation the user marks the angles of the minimum and maximum marks and enters their values. The model then only has to find the centre and the needle tip, which works across gauge designs without reading printed numbers:

$$v = v_{min} + \frac{\theta - \theta_{min}}{\theta_{max} - \theta_{min}}\,(v_{max} - v_{min})$$

**Plan, in order:**
1. **Synthetic data generator** (Python): draws gauges with random faces, fonts, tick layouts, needle angles, glare, blur and backgrounds. The needle angle is known, so labels are free.
2. **Classical baseline**: Hough circle (dial) → Canny + Hough line (needle) → angle. Gives a reference error with no training.
3. **Learned model**: small CNN predicting centre and tip keypoints; angle = atan2 of tip − centre. Trained on synthetic data, tested on a small set of real public gauge photos.
4. **INT8 export** to TFLite Micro for an ESP32-S3; float vs INT8 error on the same test set (method from step 02).
5. **On-device measurement**: latency, arena and flash use, measured with the method from step 01.

## Results (to be filled)
| Metric | Classical baseline | CNN (float) | CNN (INT8, ESP32-S3) |
|---|---|---|---|
| Mean reading error (% of full scale) | – | – | – |
| Max reading error (% of full scale) | – | – | – |
| Model size | – | – | – |
| Latency on target | – | – | – |

The real-photo test set is kept separate from all tuning, so the error on it is honest.

## Layout (planned)
```
src/synth/       synthetic gauge generator
src/classical/   Hough-based baseline
src/model/       keypoint CNN: training, evaluation, export
firmware/        ESP32-S3 sketch (camera → model → reading)
data/README.md   real test photos: sources and licences (no large files in git)
results/         metrics, plots, sample predictions
```

## Limitations
- Synthetic-to-real gap: the model is trained on drawn gauges. The real-photo test set measures how much this matters.
- Two-needle gauges, reflections and strong perspective are hard; they will be reported as failure cases, not hidden.

---
[← 06 Binary NN hardware on FPGA](../06-binary-neural-network-hardware-fpga) · [All projects](../../README.md)
