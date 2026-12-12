# Real microscopy pilot

The question is whether a detector initialized with synthetic microscopy training localizes annotated plankton better after fine-tuning on real slides. Both checkpoints are evaluated on the same held-out images. This is a microscopy experiment, not a field bloom forecast.

## Dataset and transformations

Fiifi Baidoo and Phyllis Amamoo (2026), [Bloombio Phytoplankton Microscopy Dataset](https://huggingface.co/datasets/bloombio/phytoplankton-microscopy), [DOI 10.57967/hf/9967](https://doi.org/10.57967/hf/9967), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Revision `37d4c9ae30ba698c8edca4825409daa23586bd4b`.

The script samples five train shards, one validation shard and two test shards, spaced across each sorted split. It uses the detection configuration and the original box on each annotated frame. It removes repeated source filenames and identical RGB pixel hashes, resizes the longest side to at most 640 pixels, saves JPEGs and maps all categories to one `algae-like` class. Images are neither added to Git nor included in the output artifact. The manifest preserves source IDs and coordinates for review.

This measures recovery of labeled targets. Other organisms in a frame may be unannotated. Image-level separation does not establish independence across collection sites, dates or imaging devices. Uncalibrated box counts do not estimate cells per liter, identify a species, determine toxicity or establish an event cause.

## Reproduce

Run from the repository root with a fresh `runs/real_microscopy` directory. The [CI recipe](../.github/workflows/vision.yml) selects CPU wheels. The first command below installs the extra dependencies for an existing environment with PyTorch and torchvision.

```sh
python -m pip install pyarrow huggingface_hub pillow python-dotenv ultralytics==8.4.232
python scripts/vision_real.py prepare
python scripts/vision_real.py train --epochs 12
```

The first 10 layers are frozen. The optimizer is AdamW, input resolution 320, batch size 8 and seed 42. The best checkpoint is selected using validation only. Both detectors use identical test settings. The reported precision and recall correspond to the evaluator's operating point. The runtime extraction uses its own default confidence threshold.

## Measured pilot results

[Training and evaluation log](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48999627695/job/150712979921) · [Weights, metrics, manifest and runtime observation](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48999627695/artifacts/16627169537)

186 unique frames passed preprocessing, including 116 training, 23 validation and 47 test frames. Both rows below use the same 47 real test frames.

| Checkpoint | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Original synthetic training | 0.0449 | 0.0213 | 0.0030 | 0.0012 |
| Real-image adaptation | 0.4178 | 0.3617 | 0.2736 | 0.1638 |

The application loaded the adapted weights and returned zero detections for the first test image in hash order at confidence 0.25. The low recall makes missed targets a serious limitation. Treat this checkpoint as experimental. The SHA256 of the adapted file is `943d296f16827a0d9ad390e4353e75b19868312f9036bf378290ce047c7b83b2`.

## Use with RedTide

For a local run, the checkpoint is under `runs/real_microscopy/artifact/`. Alternatively extract the Actions artifact to that directory. Verify the checkpoint hash against `metrics.json` before loading it. Keep the synthetic weight file intact for reproducibility.

```powershell
$env:YOLO_WEIGHTS = (Resolve-Path "runs/real_microscopy/artifact/real_microscopy.pt").Path
python scripts/07_multi_agent_demo.py "Describe this microscopy observation and uncertainties" --image sample.jpg
```

The same environment variable is read by Streamlit on launch. Confirm the observation's method is `yolo` and weights filename is `real_microscopy.pt`. A missing file activates the existing OpenCV fallback. The CLI report also depends on the configured language model. See `observation.json` for a detector-only application smoke test on one held-out image.
