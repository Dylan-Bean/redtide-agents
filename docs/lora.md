# Optional bilingual routing adapter

The main answer model keeps its existing weights and prompting. A separate, local
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
classifies questions as general, event, observation or forecast. The router can
ignore a suggestion when an attachment or an explicit scope provides stronger
information.

The training script freezes the transformer and extracts final hidden states for
a single four-way choice prompt. For the A/B/C/D rows of the existing output
projection it learns a low-rank update `W' = W + B @ A`. The rank is 3. All
other rows have zero update. The implementation stores only these two factors
and metadata, using a custom safetensors format. Precomputing frozen features
means CPU training needs only one pass through the base per example. Only the
scope label logits change. Turning the adapter off removes the entire update.
This experiment does not train the main answer model or test scientific accuracy.

## Reproduce on CPU

Run from the repository root in a dedicated Python 3.12 environment.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 safetensors python-dotenv
python scripts/lora_router.py
python -m unittest discover -s tests -p test_lora.py -v
```

The script writes `runs/router/router.json`, `router.safetensors` and
`predictions.json`. To repeat a run with the same base, pass
`--revision <commit-from-router.json>`. The corresponding GitHub Actions job
packages these three files in the `router-lora` artifact. Download the base
from the original model repository or use a populated local Hugging Face cache.
No API token or separate public model upload is required.

For an explicit PowerShell opt-in with the adapter files in `runs/router`:

```powershell
$env:REDTIDE_ROUTER_ADAPTER = (Resolve-Path runs/router).Path
python -c "from redtide.adapter import predict; print(predict('分析我上传的图片'))"
Remove-Item Env:REDTIDE_ROUTER_ADAPTER
```

The default is off. If the environment variable is unset, the optional training
dependencies are not imported. A missing adapter or unavailable model returns
control to the default router. Restart the app after replacing files in place.

## Interpreting the comparison

The [CPU validation run](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48999762420/job/150713417647)
used Qwen commit `7ae557604adf67be50417f59c2c2f167def9a775` and trained
2,700 parameters. Scope accuracy on this 16-question development split was
7/16 before adaptation and 16/16 with the adapter. The run also loaded the saved
weights and executed a separate inference call. The
[run artifact](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48999762420/artifacts/16627666096)
includes the per-question predictions while retained by GitHub.

The 48 training examples and 16 disjoint evaluation examples are manually written
development prompts, balanced across four labels and two languages. Every example
uses the same prompt and restricted four-token decision space before and after
adaptation. This small split tests feasibility. It cannot establish improvement
on real users, causal diagnosis, or response quality. Before enabling this by
default, collect a new set of independently labeled and de-identified requests,
split by site and incident, and compare per-scope confusion matrices. Pay
particular attention to event questions incorrectly sent to the general path.
