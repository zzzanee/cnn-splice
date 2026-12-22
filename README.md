# CNN Splice

CNN Splice is a PyTorch research project for finding potential splice donor and acceptor sites in DNA. It builds on my earlier project, `splice-finder`. I started CNN Splice to learn PyTorch and explore how much a small model can do locally.

**Available now:** command-line tools and research reports. **Planned:** a private, in-browser tool for exploring sequences, with clearly documented species coverage. There is no hosted app, bundled model or validated species group yet.

## Try it without genome data

From the repository root, using Python 3.11+ (3.12 recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/test_prediction.py
```

This exercises the scanner with temporary synthetic inputs and a test model. It checks software behavior, not biological accuracy. Run `python -m pytest -q tests` for the full application suite. CI is configured to run it on Linux, macOS and Windows with Python 3.12.

Clones need no original-machine paths, data or model weights to run the tests. For real inputs, see [moving to another machine](docs/cli.md#moving-to-another-machine).

## Use the command-line tools

| Task | Start here |
|---|---|
| Find reference genomes and their source metadata | [Unified reference table](species_references.csv) |
| Build labeled examples from your own matching FASTA and GFF3 files | [Setup and workflow](docs/cli.md#workflow) |
| Train per species or pool several species, then export a model | [Training guide](docs/cli.md#prepare-once-train-per-species-or-pooled) |
| Evaluate a saved model on CSV windows | [Prediction and evaluation](docs/cli.md#3-predict-or-evaluate-saved-models) |
| Scan both strands of a FASTA file with a trusted model bundle | [Experimental scanner](docs/scanner_pilot.md) |
| Understand coordinates, inputs and output files | [CLI reference](docs/cli.md#input-format-and-coordinates) |

## What the results mean

The development reference is **v006**, a 320-base residual CNN trained on *C. elegans*. It is not a new CLI default. Longer-context models ranked sites better in development comparisons but missed a recall requirement. The panels were reused across studies; they do not establish independent accuracy or transfer to other species.

A score is not a validated biological probability. A call missing from an annotation is not necessarily wrong. Positions without enough usable context were **not scored**, not classified as negative.

A [browser diagnostic](experiments/foundation_runtime/report.md) ran the model on one Apple M3 in Chrome. Warm synthetic 10 kb scans took a median of 1.75 s with WebGPU and 10.99 s with WASM. This was a runtime test, not a finished interface or a promise about other devices.

## Follow the project

- [Roadmap](docs/roadmap.md) — what comes next and what would justify a release.
- [Research history](docs/research_progress.md) and [foundation assessment](docs/foundation_final_assessment.md) — findings, rejected alternatives and open questions.
- [Research records](experiments/README.md) — what a clone includes, what stays local and how to preserve a run.

[MIT license](LICENSE) for the code. Reference data, annotations and dependencies retain their own licenses.
