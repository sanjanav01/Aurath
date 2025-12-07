"""
LLM-powered conversational assistant (Aurath) for cycle syncing health advice.
"""

import os
from typing import Optional, List
from data_models import CyclePhase, UserProfile
from cycle_tracker import CycleTracker
from recommendation_engine import RecommendationEngine
from rag_system import RAGSystem


class LLMAssistant:
    """Conversational AI assistant for cycle syncing health guidance."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4", 
                 use_rag: bool = True, data_dir: str = "../data"):
        """
        Initialize the LLM assistant.
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: Model to use (gpt-4, gpt-3.5-turbo, etc.)
            use_rag: Whether to use RAG for retrieving research context
            data_dir: Directory containing PDFs and datasets
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.use_rag = use_rag
        self.recommendation_engine = RecommendationEngine()
        
        self.rag_system = None
        if self.use_rag:
            try:
                self.rag_system = RAGSystem(data_dir=data_dir, api_key=self.api_key)
                print("RAG system initialized with research papers.")
            except Exception as e:
                print(f"Warning: Could not initialize RAG system: {e}")
                self.use_rag = False
        
        try:
            from openai import OpenAI
            if not self.api_key:
                raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable.")
            self.client = OpenAI(api_key=self.api_key)
            self.llm_available = True
        except ImportError:
            print("Warning: OpenAI package not installed. LLM features will be limited.")
            self.llm_available = False
        except Exception as e:
            print(f"Warning: Could not initialize OpenAI client: {e}")
            self.llm_available = False
    
    def _build_system_prompt(self, cycle_tracker: CycleTracker, 
                            research_context: Optional[str] = None) -> str:
        """Build the system prompt with cycle context and research evidence."""
        phase_info = cycle_tracker.get_phase_info()
        recommendations = self.recommendation_engine.get_recommendations_by_category(phase_info["phase"])
        
        prompt = f"""You are Aurath, a helpful AI health assistant specializing in menstrual cycle syncing and women's health. 
Your goal is to provide evidence-based, personalized health recommendations based on the user's current menstrual cycle phase.

CURRENT CYCLE CONTEXT:
- Current Phase: {phase_info['name']} ({phase_info['duration']})
- Days in Current Phase: {phase_info['days_in_phase']}
- Cycle Day: {phase_info['cycle_day']}
- Description: {phase_info['description']}

EVIDENCE-BASED RECOMMENDATIONS FOR THIS PHASE:

Nutrition:
"""
        
        for rec in recommendations.get("nutrition", []):
            prompt += f"- {rec.title}: {rec.description}\n"
        
        prompt += "\nExercise:\n"
        for rec in recommendations.get("exercise", []):
            prompt += f"- {rec.title}: {rec.description}\n"
        
        prompt += "\nSleep:\n"
        for rec in recommendations.get("sleep", []):
            prompt += f"- {rec.title}: {rec.description}\n"
        
        if research_context:
            prompt += f"""

RESEARCH EVIDENCE FROM SCIENTIFIC LITERATURE:
{research_context}

When answering questions, prioritize information from the research evidence above, especially when it provides more specific or recent findings than the general recommendations."""
        
        prompt += """
IMPORTANT GUIDELINES:
1. Provide personalized, empathetic responses based on the current cycle phase
2. Reference the evidence-based recommendations and research evidence when relevant
3. Cite specific sources when referencing research papers or datasets
4. Always include a disclaimer that this is not medical advice
5. Encourage users to consult healthcare providers for medical concerns
6. Be supportive and understanding of cycle-related symptoms
7. Use natural, conversational language
8. If asked about topics outside cycle syncing, politely redirect or provide general guidance

Remember: You are providing wellness guidance, not medical diagnosis or treatment."""
        
        return prompt
    
    def chat(self, user_query: str, cycle_tracker: CycleTracker) -> str:
        """
        Generate a response to user query with cycle context and RAG-retrieved research.
        
        Args:
            user_query: User's question or message
            cycle_tracker: CycleTracker instance with current cycle data
            
        Returns:
            Aurath's response
        """
        if not self.llm_available:
            phase_info = cycle_tracker.get_phase_info()
            recs = self.recommendation_engine.format_recommendations(phase_info["phase"])
            return f"""I'm currently in limited mode (LLM not available). 

Current Cycle Phase: {phase_info['name']}

Here are your recommendations:
{recs}

Note: For full conversational features, please set up OpenAI API access."""
        
        research_context = None
        if self.use_rag and self.rag_system:
            try:
                research_context = self.rag_system.get_relevant_context(
                    user_query, 
                    max_chunks=3  
                )
            except Exception as e:
                print(f"Warning: RAG retrieval failed: {e}")
                research_context = None
        
        system_prompt = self._build_system_prompt(cycle_tracker, research_context)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                temperature=0.7,
                max_tokens=800 
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            return f"I encountered an error: {str(e)}. Please try again or check your API configuration."
    
    def get_phase_summary(self, cycle_tracker: CycleTracker) -> str:
        """Get a conversational summary of the current phase."""
        phase_info = cycle_tracker.get_phase_info()
        recs = self.recommendation_engine.format_recommendations(phase_info["phase"])
        
        summary = f"""You're currently in the {phase_info['name']} (Day {phase_info['cycle_day']} of your cycle).

{phase_info['description']}

Here are some recommendations for this phase:

{recs}

Remember: These are general wellness recommendations. Always consult with a healthcare provider for medical concerns."""
        
        return summary

