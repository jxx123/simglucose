# Verification
From repository root, use a Python environment with upstream dependencies installed (Python 3.10/3.11 suggested; record exact versions). Run:
```sh
python -m pip install -e .
python -m unittest discover -s research/tests -v
```
Tests compare the extracted equations with the pinned baseline, not clinical measurements. They are provided as runnable tests; no execution result is claimed until actually run. Capture terminal output and commit hash. Do not edit the baseline to make tests pass.
