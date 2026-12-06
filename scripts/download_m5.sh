#!/usr/bin/env bash
# Download the M5 Forecasting - Accuracy data from Kaggle (free).
# 1. Kaggle account -> Settings -> API -> "Create New Token" -> kaggle.json
# 2. Put it at ~/.kaggle/kaggle.json   (chmod 600 ~/.kaggle/kaggle.json)
# 3. Join the competition once in the browser to accept the rules:
#    https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules
set -euo pipefail
mkdir -p data/raw
pip install -q kaggle
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip -o data/raw/m5-forecasting-accuracy.zip -d data/raw
rm data/raw/m5-forecasting-accuracy.zip
ls -lh data/raw
