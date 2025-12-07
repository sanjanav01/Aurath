"""
Recommendation engine for cycle-synced health advice.
"""

from data_models import CyclePhase, Recommendation
from typing import List, Dict


class RecommendationEngine:
    """Generates personalized recommendations based on cycle phase."""
    
    def __init__(self):
        self.recommendations_db = self._initialize_recommendations()
    
    def _initialize_recommendations(self) -> Dict[CyclePhase, List[Recommendation]]:
        """Initialize the recommendation database with phase-specific advice."""
        recommendations = {
            CyclePhase.MENSTRUAL: [
                Recommendation(
                    phase=CyclePhase.MENSTRUAL,
                    category="nutrition",
                    title="Iron-Rich Foods",
                    description="Focus on iron-rich foods to replenish what's lost during your period. Include red meat, seafood, iron-enriched cereals, dried fruits, nuts, legumes, and green leafy vegetables. Aim for 18mg of iron daily.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.MENSTRUAL,
                    category="nutrition",
                    title="Vitamin C for Iron Absorption",
                    description="Consume Vitamin C (citrus fruits, bell peppers) alongside iron-rich foods to enhance absorption.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.MENSTRUAL,
                    category="nutrition",
                    title="Omega-3 Fatty Acids",
                    description="Foods rich in omega-3 fatty acids (salmon, flax seeds, walnuts) may help reduce menstrual cramping due to anti-inflammatory effects.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.MENSTRUAL,
                    category="exercise",
                    title="Gentle Movement",
                    description="Listen to your body. If you feel up to it, gentle exercises like yoga, barre, or Pilates can help boost mood and reduce menstrual pain. Rest if needed.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.MENSTRUAL,
                    category="sleep",
                    title="Extra Rest",
                    description="You may need extra rest during your period. Consider allowing for an extra hour of sleep or a late afternoon nap.",
                    evidence_source="NY Presbyterian Health Matters"
                )
            ],
            CyclePhase.FOLLICULAR: [
                Recommendation(
                    phase=CyclePhase.FOLLICULAR,
                    category="nutrition",
                    title="Lean Proteins & Complex Carbs",
                    description="Support your rising energy levels with lean proteins (chicken, fish) and complex carbohydrates (brown rice, quinoa).",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.FOLLICULAR,
                    category="nutrition",
                    title="Cruciferous Vegetables",
                    description="Include broccoli, cabbage, and cauliflower to help balance increasing estrogen levels.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.FOLLICULAR,
                    category="exercise",
                    title="Build Intensity Gradually",
                    description="As your energy increases, gradually increase workout intensity. Try weight training, running, or spin classes.",
                    evidence_source="NY Presbyterian Health Matters"
                )
            ],
            CyclePhase.OVULATORY: [
                Recommendation(
                    phase=CyclePhase.OVULATORY,
                    category="nutrition",
                    title="B Complex Vitamins",
                    description="If trying to conceive, take B complex vitamins to reduce risk of certain brain and neurological conditions in early pregnancy.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.OVULATORY,
                    category="nutrition",
                    title="Folic Acid & Iron",
                    description="Eat foods rich in iron and folic acid: green leafy vegetables, eggs, whole grains, and fresh fruits.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.OVULATORY,
                    category="exercise",
                    title="Peak Performance",
                    description="This is typically when you feel your best. Take advantage of high energy and mood for peak performance activities.",
                    evidence_source="NY Presbyterian Health Matters"
                )
            ],
            CyclePhase.LUTEAL: [
                Recommendation(
                    phase=CyclePhase.LUTEAL,
                    category="nutrition",
                    title="Fiber & Anti-Inflammatory Foods",
                    description="Incorporate fiber and anti-inflammatory foods to support mood and ease bloating. Focus on brightly colored vegetables and fruits, healthy fats (avocado, nuts), and fresh fish like salmon.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.LUTEAL,
                    category="nutrition",
                    title="Reduce Bloating",
                    description="Minimize bloating by limiting carbonated beverages, avoiding straws, and reducing gum chewing. Limit alcohol, caffeine, and high-salt foods.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.LUTEAL,
                    category="nutrition",
                    title="Ginger for Bloating",
                    description="Ginger (raw, tea, or candy) can help reduce bloating symptoms.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.LUTEAL,
                    category="exercise",
                    title="Moderate Intensity",
                    description="Listen to your body. Moderate intensity exercises are often best during this phase.",
                    evidence_source="NY Presbyterian Health Matters"
                ),
                Recommendation(
                    phase=CyclePhase.LUTEAL,
                    category="sleep",
                    title="Manage Anxiety & Sleep",
                    description="Anxiety may affect sleep during this phase. Manage caffeine, blue light exposure, and establish a relaxing nighttime routine (warm bath, reading).",
                    evidence_source="NY Presbyterian Health Matters"
                )
            ]
        }
        return recommendations
    
    def get_recommendations(self, phase: CyclePhase, category: str = None) -> List[Recommendation]:
        """Get recommendations for a specific phase, optionally filtered by category."""
        phase_recs = self.recommendations_db.get(phase, [])
        
        if category:
            return [rec for rec in phase_recs if rec.category == category]
        
        return phase_recs
    
    def get_recommendations_by_category(self, phase: CyclePhase) -> Dict[str, List[Recommendation]]:
        """Get recommendations organized by category."""
        all_recs = self.get_recommendations(phase)
        categorized = {}
        
        for rec in all_recs:
            if rec.category not in categorized:
                categorized[rec.category] = []
            categorized[rec.category].append(rec)
        
        return categorized
    
    def format_recommendations(self, phase: CyclePhase, category: str = None) -> str:
        """Format recommendations as a readable string."""
        recs = self.get_recommendations(phase, category)
        
        if not recs:
            return "No recommendations available for this phase."
        
        formatted = []
        for rec in recs:
            formatted.append(f"**{rec.title}** ({rec.category})")
            formatted.append(f"  {rec.description}")
            if rec.evidence_source:
                formatted.append(f"  Source: {rec.evidence_source}")
            formatted.append("")
        
        return "\n".join(formatted)


