# Aurath: The AI Health Assistant for Women Through Cycle Syncing

**Table of Contents**
1. [Project Overview](#project-overview)
2. [Quick Start Guide](#quick-start-guide)
3. [Project Plan](#project-plan)
4. [RAG System Implementation](#rag-system-implementation)
5. [RAG Setup Guide](#rag-setup-guide)
6. [System Architecture](#system-architecture)
7. [References](#references)


# Project Overview

This project aims to develop an AI-powered health assistant that provides personalized recommendations to women based on their menstrual cycle phases. The assistant leverages the concept of "cycle syncing" - adjusting lifestyle habits (diet, exercise, sleep) to align with different phases of the menstrual cycle to optimize health and well-being.

## Problem Statement

Many women experience symptoms throughout their menstrual cycle (fatigue, cramps, mood swings, bloating) that can significantly impact their daily lives. Current period tracking apps primarily focus on prediction and fertility, but few provide actionable, AI-driven recommendations tailored to each cycle phase. Aurath addresses the gap by creating an intelligent assistant that offers personalized health guidance based on cycle phase, symptoms, and individual patterns.

## Key Features

1. **Cycle Phase Detection**: Automatically identifies current menstrual cycle phase (Menstrual, Follicular, Ovulatory, Luteal)
2. **Personalized Recommendations**: Provides tailored advice for:
   - Nutrition (iron-rich foods, anti-inflammatory options, etc.)
   - Exercise (intensity and type recommendations)
   - Sleep optimization
   - Symptom management
3. **Symptom Tracking**: Allows users to log symptoms, mood, and other health metrics
4. **LLM-Powered Conversations**: Natural language interaction for health queries
5. **Evidence-Based Guidance**: Recommendations grounded in medical research on cycle syncing
6. **RAG (Retrieval Augmented Generation)**: 
   - Automatically parses and indexes research papers (PDFs)
   - Integrates insights from the mcPHASES dataset
   - Retrieves relevant research context to enhance LLM responses
   - Provides citations and evidence-based answers

## Project Structure

```
Aurath/
├── README.md
├── report/
│   └── (ACM-style report)
├── presentation/
│   └── (Presentation slides)
├── code/
│   ├── cycle_tracker.py          # Cycle phase detection logic
│   ├── recommendation_engine.py  # AI recommendation system
│   ├── llm_assistant.py          # LLM integration for conversations
│   ├── rag_system.py             # RAG system for research papers & datasets
│   ├── mcphases_loader.py        # mcPHASES dataset loader
│   ├── data_models.py            # Data structures for cycles, symptoms
│   ├── main.py                   
│   ├── setup_rag.py              # Script to test RAG system setup
│   └── requirements.txt          
├── data/
│   ├── *.pdf                     # Research papers
│   ├── mcphases/                 # physionet mcPHASES dataset
│   └── README.md                 # Data directory documentation
└── notebooks/
    └── analysis.ipynb            # Data analysis and experimentation
```

# Quick Start Guide

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r code/requirements.txt
   ```

2. **Set up environment variables (optional, for LLM features):**
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

## Running the Application

### Command Line Interface

```bash
cd code
python main.py
```

The application will prompt you for:
- Last period start date (YYYY-MM-DD)
- Average cycle length (default: 28 days)

Then you can:
1. View current cycle phase
2. Get personalized recommendations
3. Chat with AI assistant (requires API key)
4. Get phase summary

### Using in Python Code

```python
from datetime import datetime
from code.data_models import CycleData
from code.cycle_tracker import CycleTracker
from code.recommendation_engine import RecommendationEngine

# Create cycle data
cycle_data = CycleData(
    user_id="user_1",
    last_period_start=datetime(2025, 11, 1),
    cycle_length=28
)

# Initialize tracker
tracker = CycleTracker(cycle_data)

# Get current phase info
phase_info = tracker.get_phase_info()
print(f"Current phase: {phase_info['name']}")

# Get recommendations
engine = RecommendationEngine()
recs = engine.get_recommendations(tracker.get_current_phase())
for rec in recs:
    print(f"{rec.title}: {rec.description}")
```

### Using the LLM Assistant

```python
from code.llm_assistant import LLMAssistant
import os

# Initialize assistant (requires API key)
assistant = LLMAssistant(api_key=os.getenv("OPENAI_API_KEY"))

# Chat with context
response = assistant.chat("What should I eat today?", tracker)
print(response)
```