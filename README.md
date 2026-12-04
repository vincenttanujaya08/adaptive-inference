# Adaptive Inference

Adaptive Inference is a research project on scheduling online machine learning inference on a single CPU machine. It studies how grouping prediction requests affects throughput, tail latency, and reliability as the arrival rate changes.

**Status.** A one-image CPU inference baseline is available. Scheduling, API serving, and benchmarking are pending.

## Run one prediction

The baseline uses TorchVision's MobileNetV3-Small with `IMAGENET1K_V1` weights and one PyTorch CPU thread. It was verified with Python 3.14 on macOS arm64.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python predict.py /path/to/image.jpg
```

The command prints the top ImageNet label and its softmax score. TorchVision downloads the weights to the local PyTorch cache on the first run. Use a local image or a labeled sample from the [Imagenette validation split](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.Imagenette.html). Images stored in `data/` are ignored by Git.

## Research question

Under which request arrival patterns can adaptive batching complete more predictions within an end-to-end latency objective than individual inference or fixed batching policies? A larger batch can spread execution overhead across more requests, while waiting to fill it consumes part of the latency budget.

## MVP scope

- Serve one lightweight pretrained model on a single machine using CPU inference.
- Establish a Python baseline that processes one request per model invocation and verifies prediction correctness.
- Introduce a bounded request queue and compare a fixed batch limit with immediate dispatch, dispatch with a bounded batch wait, and an adaptive batch limit based on additive increase and multiplicative decrease (AIMD).
- Preserve request-to-result mapping and define behavior for cancellation, timeouts, queue saturation, and worker failures.

The initial scope excludes GPU acceleration, distributed serving, multiple models, prediction caching, ensembles, model training, and production deployment infrastructure. A Go scheduler with a Python worker is a candidate for a later comparison. That comparison must account for serialization, interprocess communication, and scheduling overhead.

## Evaluation

Run each policy with the same model, inputs, CPU thread configuration, and request arrival traces. Include low, steady, bursty, and overload traffic. Report the offered request rate, successful throughput, end-to-end P50/P95/P99 latency, and the share of offered requests completed successfully within the latency objective. Report rejections, timeouts, cancellations, and other failures alongside successful requests. Measure queue wait, batch formation wait, and model execution using separate timing intervals.

The numerical latency objective is open. The baseline will characterize model execution before adaptive policies are evaluated.

## Research reference

The scheduling design draws on Clipper's batching, dynamic batch sizing, and delayed dispatch methods. The project will implement these ideas independently for a single CPU worker and evaluate latency from the client's perspective. See §4.3, pp. 617–619, in [Crankshaw et al., *Clipper: A Low-Latency Online Prediction Serving System* (NSDI 2017)](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf#page=6).
