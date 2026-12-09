#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
echo "Creating llmsyn Conda environment..."
conda env create -f environment.yml

echo "Checking dependencies..."
conda run -n llmsyn python -c "import pandas, openai, matplotlib, numpy, scipy, sklearn; print('Dependencies are available.')"

cat <<'EOF'
Setup complete. Activate with: conda activate llmsyn
Verify offline: python -m unittest discover -s tests -v
No API key or patient data is needed for verification.
If the environment already exists, update it explicitly with:
  conda env update -f environment.yml
See README.md before any authorized evaluation or generation.
EOF
