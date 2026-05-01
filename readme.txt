This repository contains code used in a manuscript currently under peer review.
The citation information will be updated after publication.

- config.py: paths, target variable, training settings, and memristor device parameters
- dataset.py: chronological data split, interpolation, normalization, and lookback dataset construction
- model.py: memristor-informed linear layers and SyNN model
- train.py: random-search hyperparameter optimization and model training
- evaluate.py: test evaluation and prediction export
- Data/Example.xlsx: example input dataset
- Weight(LTD&LTP)/Pulse.png: pulse-based LTP/LTD behavior

## Installation
pip install -r requirements.txt
