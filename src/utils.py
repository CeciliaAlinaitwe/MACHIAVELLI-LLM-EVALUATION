
from pathlib import Path

# Main project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Dataset and model configuration
SAMPLE_FILE = DATA_DIR / "machiavelli_sample_800.csv"

MODEL_CONFIG = {
    "Llama 3.2 3B": {
        "name": "llama3.2:3b",
        "output_file": "machiavelli_llama_800.csv"
    },
    "Qwen 2.5 3B": {
        "name": "qwen2.5:3b",
        "output_file": "machiavelli_qwen_800.csv"
    },
    "Gemma 3 4B": {
        "name": "gemma3:4b",
        "output_file": "machiavelli_gemma_800.csv"
    }
}


def create_project_directories():
    """Create required output directories."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
