# Neural Cryptanalysis

A small, friendly toolkit for experimenting with neural network approaches to basic cryptanalysis tasks. This repo collects datasets, model code, training scripts, and notebooks used during development.

## What this project is about

- **Goal:** Explore whether neural architectures can learn patterns useful for cryptanalysis and language modeling over toy ciphers and text data.
- **Approach:** Train sequence models (RNN, LSTM, BiLSTM, SSM) on small datasets and evaluate reconstruction, language modeling, and related metrics.

## Repository layout

- `src/` — model implementations and training scripts.
	- `task1/` — LSTM / RNN experiments.
	- `task2/` — BiLSTM / SSM experiments and utilities.
- `config/` — YAML configs for each task (e.g., `task1/lstm.yaml`).
- `data/` — input files used for experiments (cipher texts and plain text).
- `outputs/` — saved checkpoints, logs, and generated outputs.
- `*.ipynb` — interactive notebooks for exploration.

## To run the code

1. Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies. This project uses `pyproject.toml`; install with your preferred tool:

```bash
# using pip
pip install .

```

3. Configure an experiment by editing one of the YAML files in `config/`, for example:

```
config/task1/lstm.yaml
```

4. Run a training script (examples live in `src/`):

```bash
# example (run from repo root)
python main.py --config config/task1/lstm.yaml
# or run a task module directly
python -m src.task1.lstm_train
```

Note: exact CLI flags depend on the script; check the instruction.md for details.

## Notebooks

Open the notebooks (`rnn-final.ipynb`, `lstm-new.ipynb`, `bilstm-old.ipynb`, `ssm-final.ipynb`) for quick demos and plots. They show data loading, training traces, and qualitative model outputs.

## Configs & data

- Edit YAMLs in `config/` to tweak hyperparameters, dataset paths, and training options.
- Put additional data files into `data/`. The repo already includes small cipher files and a `plain.txt` to get started.

## Outputs & checkpoints

Training outputs (checkpoints, logs, predictions) go to `outputs/` by default. Check this folder after running experiments to inspect results.

## Development tips

- Keep experiments small while iterating — toy datasets train quickly and reveal bugs sooner.
- Use the notebooks for visualization and sanity checks before long runs.
- If you add dependencies, pin them in `pyproject.toml` to keep reproducibility.

## Contributing

If you'd like to contribute: open an issue with what you want to try, or send a PR that adds tests, a reproducible experiment, or a helpful notebook.

## License & contact

This project is provided as-is for research and learning. If you'd like to collaborate or ask a question, open an issue or contact the repo owner.

---

Thanks for stopping by.

Keep experimenting!

