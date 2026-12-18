# PixelProof: Visual Question Generation through Forward–Inverse Agreement

<div align="center">
    <p style="font-size: 45px;"> by
        <a href="https://taesiri.ai/">Mohammad Reza Taesiri</a>,
        <a href="https://brandon-collins7.github.io/">Brandon Collins</a><sup>1</sup>,
        <a href="https://loganbolton.github.io/">Logan Bolton</a><sup>2</sup>,
        <a href="https://scribblethink.org/">JP Lewis</a><sup>3</sup>,
        <a href="https://anhnguyen.me/">Anh Totti Nguyen</a><sup>1</sup>
    </p>
    <p>
        <sup>1</sup>Auburn University, <sup>2</sup>New York University, <sup>3</sup>Victoria University of Wellington
    </p>

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1d4ed8.svg)](https://projectpixelproof.github.io/)
[![Website](http://img.shields.io/badge/Website-4b44ce.svg)](https://projectpixelproof.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.04657-b31b1b.svg)](https://arxiv.org/abs/2612.04657)
[![Hugging Face Models and Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20%26%20Datasets-red)](https://huggingface.co/collections/PixelProof/models-and-datasets-6ab5721714129252f17c21fd)

🌟 **Accepted to ICLR 2027** 🌟

</div>

[![Watch the PixelProof teaser](https://projectpixelproof.github.io/static/videos/pixelproof-teaser-poster.jpg)](https://projectpixelproof.github.io/#teaser)

[▶ Watch Summary Video](https://projectpixelproof.github.io/#teaser)

Models improve fastest where answers can be checked automatically, as in math and code.
Images have had no such check: a program can draw a picture and claim an answer, but
nothing guarantees that answer is visible in the picture. PixelProof adds the missing
check. Every question comes with a second program that must recover the answer from the
pixels alone.

1. A coding agent writes a question and the code that draws it.
2. A second program must find the answer from the image alone.
3. If both answers match, the question is kept.

![The generation loop: a coding agent, given instructions and past questions, writes a question world (sampler, renderer, forward program, inverse program) and submits it to the verifier. Python code checks that the forward and inverse answers agree, with no VLM judge. Matching worlds are kept as verified questions and the next episode builds on them; on a mismatch the agent fixes the world and resubmits.](docs/assets/generation-loop.png)

### Example generated questions

![Eight generated questions with their verified answers: counting guitar strings, tracing a winding cable, following a maze path, water depth after removing a column, finding the cell that holds an island together, matching a rotated and flipped glyph, rerouting a ball, and comparing the lengths of two routes.](docs/assets/examples.png)

## Experiments

| Experiment | Paper | Walkthrough |
| --- | --- | --- |
| Profile-steered generation | §4.1 | [`examples/rq1`](examples/rq1/README.md) |
| Spatially-steered generation | §4.2 | [`examples/rq2`](examples/rq2/README.md) |
| Model-feedback-steered generation | §4.5 | [`examples/rq3`](examples/rq3/README.md) |
| Training on generated questions | §4.7 | [`examples/rq4`](examples/rq4/README.md) |

Presets are included for Codex, Claude Code, and OpenCode (through OpenRouter). The
fine-tuning experiment needs a CUDA GPU and its own `finetune` extra; see its
walkthrough.

## Run your first example

Requires Python 3.12, Git, [uv](https://docs.astral.sh/uv/), and Docker with Compose. No
GPU is needed.

**1. Install and smoke-test** (no model calls, no credentials):

```bash
uv sync --locked --extra runner --group dev
bash harbor/build_latex_tikz_runtime.sh
uv run --extra runner python -m scripts.doctor
uv run --extra runner python -m scripts.docker_smoke
```

**2. Prepare a campaign and preview what the agent sees** (still no model calls):

```bash
bash examples/rq1/prepare.sh --agent codex --profile tracing --id rq1_tracing_demo
uv run --extra runner python -m scripts.release preview \
  --campaign campaigns/rq1_tracing_demo.toml --out artifacts/rq1-preview
```

**3. [Authenticate](docs/AUTHENTICATION.md), then freeze and run.** The last command
**starts a paid campaign**:

```bash
uv run --extra runner python -m scripts.release freeze \
  --campaign campaigns/rq1_tracing_demo.toml
git add campaigns/rq1_tracing_demo.toml
git commit -m "Freeze profile-steered tracing campaign"
bash examples/run_campaign.sh rq1_tracing_demo
```

Results are written to `artifacts/<campaign-id>/`. The default budget is 20 minutes of
agent time; add `--agent-seconds 21600` when preparing for the paper's six hours. The
runner needs a clean Git working tree, so run `git init` and commit first if you
downloaded a source ZIP.

## More

- [All walkthroughs](examples/README.md)
- [Setup and troubleshooting](docs/SETUP.md) · [Agent inputs](docs/INPUTS.md) · [Release notes](docs/RELEASE_NOTES.md) · [Validation](docs/VALIDATION.md)
- Tests: `uv run --extra runner pytest -q`

## Citation

```bibtex
@misc{taesiri2026pixelproofvisualquestiongeneration,
  title={PixelProof: Visual Question Generation through Forward-Inverse Agreement},
  author={Mohammad Reza Taesiri and Brandon Collins and Logan Bolton and JP Lewis and Anh Totti Nguyen},
  year={2026},
  eprint={2612.04657},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.04657},
}
```

Licensed under [CC BY-NC 4.0](LICENSE). Dependencies retain their own licenses.
