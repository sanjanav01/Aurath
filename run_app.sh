#!/bin/bash

cd "$(dirname "$0")"
source venv/bin/activate

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

cd code
python main.py
