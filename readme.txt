This repository contains the code used in the following article:

Jeung, M., Son, G., Kim, M. Baek, S-S. Energy-efficient water quality modeling using memristor-based neuromorphic computing. npj Clean Water (2026). https://doi.org/10.1038/s41545-026-00586-3

If you use this code, please cite the article above.

- config.py: paths, target variable, training settings, and memristor device parameters
- dataset.py: chronological data split, interpolation, normalization, and lookback dataset construction
- model.py: memristor-informed linear layers and SyNN model
- train.py: random-search hyperparameter optimization and model training
- evaluate.py: test evaluation and prediction export
- Data/Example.xlsx: example input dataset
- Weight(LTD&LTP)/Pulse.png: pulse-based LTP/LTD behavior

## Installation
pip install -r requirements.txt
