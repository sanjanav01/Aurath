from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional, Dict
from enum import Enum


class CyclePhase(Enum):
    MENSTRUAL = "menstrual"
    FOLLICULAR = "follicular"
    OVULATORY = "ovulatory"
    LUTEAL = "luteal"


@dataclass
class CycleData:
    user_id: str
    last_period_start: datetime
    cycle_length: int = 28
    current_date: Optional[datetime] = None
    
    def __post_init__(self):
        if self.current_date is None:
            self.current_date = datetime.now()
    
    @property
    def days_since_period_start(self) -> int:
        delta = self.current_date - self.last_period_start
        return delta.days
    
    @property
    def current_phase(self) -> CyclePhase:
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
    date: datetime
    symptoms: List[str] = field(default_factory=list)
    mood: Optional[str] = None
    energy_level: Optional[int] = None
    notes: Optional[str] = None


@dataclass
class Recommendation:
    phase: CyclePhase
    category: str
    title: str
    description: str
    evidence_source: Optional[str] = None


@dataclass
class UserProfile:
    user_id: str
    cycle_data: CycleData
    symptom_logs: List[SymptomLog] = field(default_factory=list)
    preferences: Dict[str, any] = field(default_factory=dict)


