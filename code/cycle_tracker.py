"""
Cycle phase detection and tracking logic.
"""

from datetime import datetime, timedelta
from data_models import CycleData, CyclePhase


class CycleTracker:
    """Handles menstrual cycle phase detection and tracking."""
    
    def __init__(self, cycle_data: CycleData):
        self.cycle_data = cycle_data
    
    def get_current_phase(self) -> CyclePhase:
        """Get the current cycle phase."""
        return self.cycle_data.current_phase
    
    def get_phase_info(self) -> dict:
        """Get comprehensive information about current phase."""
        phase = self.cycle_data.current_phase
        days_in_phase = self.cycle_data.days_in_current_phase
        days_until_next = self.cycle_data.days_until_next_phase
        
        phase_descriptions = {
            CyclePhase.MENSTRUAL: {
                "name": "Menstrual Phase",
                "duration": "Days 1-5",
                "description": "Your period is occurring. Focus on rest, iron-rich foods, and gentle movement."
            },
            CyclePhase.FOLLICULAR: {
                "name": "Follicular Phase",
                "duration": "Days 1-14",
                "description": "Your body is preparing for ovulation. Energy levels are rising - great time for building strength."
            },
            CyclePhase.OVULATORY: {
                "name": "Ovulatory Phase",
                "duration": "Days 14-17",
                "description": "Ovulation is occurring. This is typically when you feel your best - peak energy and mood."
            },
            CyclePhase.LUTEAL: {
                "name": "Luteal Phase",
                "duration": "Days 15-28",
                "description": "Post-ovulation phase. Progesterone rises, which may cause bloating and mood changes."
            }
        }
        
        info = phase_descriptions[phase].copy()
        info.update({
            "phase": phase.value,
            "days_in_phase": days_in_phase,
            "days_until_next_phase": days_until_next,
            "cycle_day": (self.cycle_data.days_since_period_start % self.cycle_data.cycle_length) + 1
        })
        
        return info
    
    def predict_next_period(self) -> datetime:
        """Predict the start date of the next period."""
        days_until_next = self.cycle_data.days_until_next_phase
        if self.cycle_data.current_phase == CyclePhase.MENSTRUAL:
            # if currently in menstrual phase, next period is after full cycle
            days_until_next = self.cycle_data.cycle_length - self.cycle_data.days_in_current_phase
        
        return self.cycle_data.current_date + timedelta(days=days_until_next)
    
    def get_cycle_summary(self) -> dict:
        """Get a summary of the current cycle status."""
        phase_info = self.get_phase_info()
        next_period = self.predict_next_period()
        
        return {
            "current_phase": phase_info,
            "next_period_predicted": next_period.strftime("%Y-%m-%d"),
            "cycle_length": self.cycle_data.cycle_length,
            "last_period_start": self.cycle_data.last_period_start.strftime("%Y-%m-%d")
        }


