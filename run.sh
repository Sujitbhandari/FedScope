#!/bin/bash
# FedScope Run Script
# This script activates the virtual environment and runs the analysis

cd "$(dirname "$0")"
source venv/bin/activate
python3 main.py

