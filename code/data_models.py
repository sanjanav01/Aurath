"""
Data models for cycle tracking and Aurath.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional, Dict
from enum import Enum


class CyclePhase(Enum):
    """Menstrual cycle phases."""
    MENSTRUAL = "menstrual"      # Days 1-5
    FOLLICULAR = "follicular"    # Days 1-14
    OVULATORY = "ovulatory"      # Days 14-17
    LUTEAL = "luteal"            # Days 15-28


@dataclass
class CycleData:
    """Represents a user's menstrual cycle information."""
    user_id: str
    last_period_start: datetime
    cycle_length: int = 28  # Average cycle length in days
    current_date: Optional[datetime] = None
    
    def __post_init__(self):
        if self.current_date is None:
            self.current_date = datetime.now()
    
    @property
    def days_since_period_start(self) -> int:
        """Calculate days since last period started."""
        delta = self.current_date - self.last_period_start
        return delta.days
    
    @property
    def current_phase(self) -> CyclePhase:
        """Determine current cycle phase."""
        day = self.days_since_period_start % self.cycle_length
        
        if day < 5:
            return CyclePhase.MENSTRUAL
        elif day < 14:
            return CyclePhase.FOLLICULAR
        elif day < 17:
            return CyclePhase.OVULATORY
        else:
            return CyclePhase.LUTEAL
    
    @property
    def days_in_current_phase(self) -> int:
        """Days into current phase."""
        day = self.days_since_period_start % self.cycle_length
        
        if day < 5:
            return day
        elif day < 14:
            return day
        elif day < 17:
            return day - 14
        else:
            return day - 15
    
    @property
    def days_until_next_phase(self) -> int:
        """Days until next phase transition."""
        day = self.days_since_period_start % self.cycle_length
        
        if day < 5:
            return 5 - day
        elif day < 14:
            return 14 - day
        elif day < 17:
            return 17 - day
        else:
            return self.cycle_length - day


@dataclass
class SymptomLog:
    """Log of symptoms and health metrics."""
    date: datetime
    symptoms: List[str] = field(default_factory=list)
    mood: Optional[str] = None
    energy_level: Optional[int] = None  # 1-10 scale
    notes: Optional[str] = None


@dataclass
class Recommendation:
    """A health recommendation for a specific cycle phase."""
    phase: CyclePhase
    category: str  # "nutrition", "exercise", "sleep", "lifestyle"
    title: str
    description: str
    evidence_source: Optional[str] = None


@dataclass
class UserProfile:
    """User profile with cycle and symptom history."""
    user_id: str
    cycle_data: CycleData
    symptom_logs: List[SymptomLog] = field(default_factory=list)
    preferences: Dict[str, any] = field(default_factory=dict)


