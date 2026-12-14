# Development

[← Project overview](../README.md)

Run from the repository root using the configured Python 3.11 environment.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q tripmind training evaluation scripts app.py
```

Format changed Python files with `.venv/bin/python -m black <files>`. The [Black configuration](../pyproject.toml) defines a 100-character line length and Python 3.11 target. All dependencies, including Black, are installed from `requirements.txt`. Full data/model/UI checks require local artifacts; external API checks are opt-in. See [Evaluation](EVALUATION.md).

Use focused PRs; include verification commands, preserve source provenance and avoid changes to frozen cohorts or published results without a reproducibility justification. Do not commit credentials, generated datasets, weights or reports. Keep operational instructions under `docs/`.

Project code and original documentation are distributed under the [MIT License](../LICENSE). Third-party datasets, model weights and images retain their own terms.

## Continuous integration

The `CI` workflow checks Python/shell syntax and runs the regression suite on CPU. It does not download datasets or model weights, use paid APIs, or claim to validate GPU training and browser rendering. Run the full server checks in [Evaluation](EVALUATION.md) before deployment.
