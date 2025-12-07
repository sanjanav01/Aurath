#!/usr/bin/env python3
"""
Simple script to execute notebook cells.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

# Execute notebook cells manually
exec(open('notebooks/analysis.ipynb').read())

