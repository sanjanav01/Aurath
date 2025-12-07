"""
Main application entry point for Aurath.
"""

import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

from data_models import CycleData, UserProfile
from cycle_tracker import CycleTracker
from recommendation_engine import RecommendationEngine
from llm_assistant import LLMAssistant

load_dotenv()


def print_header():
    """Print application header."""
    print("=" * 60)
    print("Aurath: Cycle Syncing for Women")
    print("=" * 60)
    print()


def get_user_cycle_data():
    """Get cycle data from user input."""
    print("Let's set up your cycle information:")
    print()
    
    # get last period start date
    while True:
        date_str = input("Enter your last period start date (YYYY-MM-DD): ")
        try:
            last_period = datetime.strptime(date_str, "%Y-%m-%d")
            break
        except ValueError:
            print("Invalid date format. Please use YYYY-MM-DD")
    
    # get cycle length
    cycle_length_str = input("Enter your average cycle length in days (default: 28): ")
    cycle_length = int(cycle_length_str) if cycle_length_str.strip() else 28
    
    return CycleData(
        user_id="user_1",
        last_period_start=last_period,
        cycle_length=cycle_length
    )


def display_phase_info(tracker: CycleTracker):
    """Display current phase information."""
    phase_info = tracker.get_phase_info()
    summary = tracker.get_cycle_summary()
    
    print("\n" + "=" * 60)
    print("CURRENT CYCLE STATUS")
    print("=" * 60)
    print(f"Phase: {phase_info['name']}")
    print(f"Cycle Day: {phase_info['cycle_day']}")
    print(f"Days in Phase: {phase_info['days_in_phase']}")
    print(f"Days Until Next Phase: {phase_info['days_until_next_phase']}")
    print(f"\nDescription: {phase_info['description']}")
    print(f"\nNext Period Predicted: {summary['next_period_predicted']}")
    print("=" * 60)
    print()


def display_recommendations(tracker: CycleTracker, engine: RecommendationEngine):
    """Display recommendations for current phase."""
    phase = tracker.get_current_phase()
    categorized_recs = engine.get_recommendations_by_category(phase)
    
    print("\n" + "=" * 60)
    print("PERSONALIZED RECOMMENDATIONS")
    print("=" * 60)
    
    for category, recs in categorized_recs.items():
        print(f"\n{category.upper()}:")
        print("-" * 60)
        for rec in recs:
            print(f"\n{rec.title}")
            print(f"  {rec.description}")
            if rec.evidence_source:
                print(f"  [Source: {rec.evidence_source}]")
    
    print("\n" + "=" * 60)
    print()


def interactive_chat(tracker: CycleTracker, assistant: LLMAssistant):
    """Interactive chat mode with Aurath."""
    print("\n" + "=" * 60)
    print("CHAT WITH AURATH")
    print("=" * 60)
    print("Type 'exit' to return to main menu")
    print("Type 'help' for example questions")
    print("=" * 60)
    print()
    
    help_examples = [
        "What should I eat during this phase?",
        "What exercises are best for me right now?",
        "Why do I feel bloated?",
        "How can I improve my sleep?",
        "What are the benefits of cycle syncing?"
    ]
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() == 'exit':
            break
        elif user_input.lower() == 'help':
            print("\nExample questions:")
            for example in help_examples:
                print(f"  - {example}")
            print()
            continue
        elif not user_input:
            continue
        
        response = assistant.chat(user_input, tracker)
        print(f"\nAurath: {response}\n")


def main_menu(tracker: CycleTracker, engine: RecommendationEngine, assistant: LLMAssistant):
    """Main menu for user interaction."""
    while True:
        print("\n" + "=" * 60)
        print("MAIN MENU")
        print("=" * 60)
        print("1. View current cycle phase")
        print("2. View recommendations")
        print("3. Chat with Aurath")
        print("4. Get phase summary")
        print("5. Exit")
        print("=" * 60)
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            display_phase_info(tracker)
        elif choice == '2':
            display_recommendations(tracker, engine)
        elif choice == '3':
            interactive_chat(tracker, assistant)
        elif choice == '4':
            summary = assistant.get_phase_summary(tracker)
            print("\n" + "=" * 60)
            print("PHASE SUMMARY")
            print("=" * 60)
            print(summary)
        elif choice == '5':
            print("\nThank you for using Aurath!")
            break
        else:
            print("Invalid choice. Please try again.")


def main():
    """Main application function."""
    print_header()
    
    # get user cycle data
    cycle_data = get_user_cycle_data()
    
    # jnitialize components
    tracker = CycleTracker(cycle_data)
    engine = RecommendationEngine()
    
    # initialize LLM assistant with RAG 
    api_key = os.getenv("OPENAI_API_KEY")
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    assistant = LLMAssistant(api_key=api_key, use_rag=True, data_dir=data_dir)
    
    # load datasets
    if assistant.rag_system:
        # load mcPHASES dataset
        mcphases_path = os.path.join(data_dir, "mcphases", "1.0.0")
        if not os.path.exists(mcphases_path):
            mcphases_path = os.path.join(data_dir, "mcphases")
        
        if os.path.exists(mcphases_path):
            print("\nLoading mcPHASES dataset...")
            assistant.rag_system.load_mcphases_dataset(mcphases_path)
        else:
            print(f"\nNote: mcPHASES dataset not found at {mcphases_path}")
        
        # load MENST dataset from Hugging Face
        print("\nLoading MENST dataset from Hugging Face...")
        assistant.rag_system.load_menst_dataset()
    
    if not assistant.llm_available:
        print("\nNote: LLM features are in limited mode.")
        print("Set OPENAI_API_KEY environment variable for full conversational features.")
        print()
    elif assistant.use_rag and assistant.rag_system:
        print(f"\nRAG system active: {len(assistant.rag_system.documents)} document chunks loaded.")
        print("Research papers and dataset insights will be used to enhance responses.")
        print()
    
    display_phase_info(tracker)
    
    main_menu(tracker, engine, assistant)


if __name__ == "__main__":
    main()

