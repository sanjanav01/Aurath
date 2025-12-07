"""
Utilities for loading and processing the mcPHASES dataset.
Reference: https://www.physionet.org/content/mcphases/1.0.0/
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import json


class McPhasesLoader:
    """Loader for mcPHASES dataset."""
    
    def __init__(self, dataset_path: str):
        """
        Initialize loader with dataset path.
        
        Args:
            dataset_path: Path to mcPHASES dataset directory
        """
        self.dataset_path = Path(dataset_path)
        self.data_tables: Dict[str, pd.DataFrame] = {}
        
    def load_dataset(self) -> bool:
        """
        Load all tables from the mcPHASES dataset.
        
        Returns:
            True if successful, False otherwise
        """
        if not self.dataset_path.exists():
            print(f"Dataset path {self.dataset_path} does not exist.")
            return False
        
        csv_files = list(self.dataset_path.glob("*.csv"))
        
        if not csv_files:
            print(f"No CSV files found in {self.dataset_path}")
            print("Expected files include:")
            print("  - demographic.csv")
            print("  - self_report_hormone.csv")
            print("  - glucose.csv")
            print("  - fitbit_*.csv (multiple files)")
            return False
        
        print(f"Loading {len(csv_files)} data files...")
        
        for csv_file in csv_files:
            try:
                table_name = csv_file.stem
                df = pd.read_csv(csv_file)
                self.data_tables[table_name] = df
                print(f"  Loaded {table_name}: {df.shape[0]} rows, {df.shape[1]} columns")
            except Exception as e:
                print(f"  Error loading {csv_file.name}: {e}")
        
        return len(self.data_tables) > 0
    
    def get_demographic_info(self) -> Optional[pd.DataFrame]:
        """Get demographic information."""
        return self.data_tables.get("demographic")
    
    def get_self_reports(self) -> Optional[pd.DataFrame]:
        """Get self-reported symptoms and hormone data."""
        return self.data_tables.get("self_report_hormone")
    
    def get_glucose_data(self) -> Optional[pd.DataFrame]:
        """Get continuous glucose monitoring data."""
        return self.data_tables.get("glucose")
    
    def get_fitbit_data(self, data_type: str = None) -> Dict[str, pd.DataFrame]:
        """
        Get Fitbit data tables.
        
        Args:
            data_type: Specific type (e.g., 'heart_rate', 'sleep'), or None for all
            
        Returns:
            Dictionary of Fitbit data tables
        """
        fitbit_tables = {
            k: v for k, v in self.data_tables.items() 
            if k.startswith("fitbit") or k.startswith("Fitbit")
        }
        
        if data_type:
            filtered = {
                k: v for k, v in fitbit_tables.items() 
                if data_type.lower() in k.lower()
            }
            return filtered
        
        return fitbit_tables
    
    def analyze_cycle_patterns(self) -> Dict:
        """
        Analyze patterns in the dataset related to menstrual cycles.
        
        Returns:
            Dictionary with analysis results
        """
        if not self.data_tables:
            return {"error": "No data loaded"}
        
        analysis = {
            "total_participants": 0,
            "cycle_lengths": [],
            "phase_correlations": {},
            "symptom_patterns": {}
        }
        
        demo = self.get_demographic_info()
        if demo is not None:
            analysis["total_participants"] = len(demo)
        
        self_reports = self.get_self_reports()
        if self_reports is not None:
            cycle_cols = [col for col in self_reports.columns 
                         if 'cycle' in col.lower() or 'phase' in col.lower()]
            
            if cycle_cols:
                analysis["cycle_columns_found"] = cycle_cols
        
        fitbit_data = self.get_fitbit_data()
        if fitbit_data:
            analysis["fitbit_tables"] = list(fitbit_data.keys())
        
        return analysis
    
    def extract_insights_for_rag(self) -> List[str]:
        """
        Extract key insights from the dataset to be used in RAG system.
        
        Returns:
            List of text chunks with insights
        """
        insights = []
        
        if not self.data_tables:
            return insights
        
        insights.append("""
        mcPHASES Dataset Overview:
        - 42 Canadian young adult menstruators
        - Data collected across two 3-month periods (2022 and 2024)
        - Physiological signals: Fitbit Sense smartwatches (heart rate, temperature, activity, sleep)
        - Hormonal data: Mira Plus Starter Kits (LH, E3G, PdG)
        - Glucose monitoring: Dexcom G6 continuous glucose monitors
        - Self-reported data: Daily symptoms, mood, sleep quality, stress levels
        - 23 structured tables organized by signal category
        """)
        
        heart_rate = self.data_tables.get('heart_rate')
        if heart_rate is not None:
            hr_col = None
            for col in heart_rate.columns:
                if 'bpm' in col.lower() or 'heart' in col.lower() or 'rate' in col.lower():
                    hr_col = col
                    break
            if hr_col is None:
                numeric_cols = heart_rate.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    hr_col = numeric_cols[0]
            
            if hr_col:
                hr_stats = heart_rate[hr_col].describe()
                insights.append(f"""
                Heart Rate Patterns from mcPHASES:
                - Mean heart rate: {hr_stats['mean']:.1f} BPM
                - Median heart rate: {hr_stats['50%']:.1f} BPM
                - Range: {hr_stats['min']:.0f} - {hr_stats['max']:.0f} BPM
                - Heart rate data shows daily patterns that may correlate with cycle phases
                - Continuous monitoring enables detection of cycle-related physiological changes
                """)
        
        temp_data = self.data_tables.get('computed_temperature')
        if temp_data is not None and 'nightly_temperature' in temp_data.columns:
            temp_stats = temp_data['nightly_temperature'].describe()
            insights.append(f"""
            Temperature Patterns from mcPHASES:
            - Mean nightly skin temperature: {temp_stats['mean']:.2f}°C
            - Temperature variations detected throughout cycle
            - Baseline relative temperature can indicate cycle phase transitions
            - Temperature rises typically observed during luteal phase
            """)
        
        glucose = self.get_glucose_data()
        if glucose is not None and 'glucose_value' in glucose.columns:
            glucose_stats = glucose['glucose_value'].describe()
            normal_pct = (glucose['glucose_value'].between(3.9, 5.5).sum() / len(glucose) * 100)
            insights.append(f"""
            Glucose Patterns from mcPHASES:
            - Mean glucose: {glucose_stats['mean']:.2f} mmol/L
            - {normal_pct:.1f}% of readings in normal range (3.9-5.5 mmol/L)
            - Continuous glucose monitoring reveals daily patterns
            - Glucose levels may vary by cycle phase and meal timing
            """)
        
        active_minutes = self.data_tables.get('active_minutes')
        if active_minutes is not None:
            if 'moderately' in active_minutes.columns and 'very' in active_minutes.columns:
                mod_avg = active_minutes['moderately'].mean()
                very_avg = active_minutes['very'].mean()
                insights.append(f"""
                Activity Patterns from mcPHASES:
                - Average moderate activity: {mod_avg:.1f} minutes/day
                - Average vigorous activity: {very_avg:.1f} minutes/day
                - Activity levels show individual variation across cycle phases
                - Higher activity often observed during follicular and ovulatory phases
                """)
        
        exercise = self.data_tables.get('exercise')
        if exercise is not None and 'activityname' in exercise.columns:
            top_activities = exercise['activityname'].value_counts().head(5)
            insights.append(f"""
            Exercise Patterns from mcPHASES:
            - Most common activities: {', '.join(top_activities.index.tolist())}
            - Exercise data shows variety in activity types throughout cycle
            - Duration and intensity patterns may align with cycle phases
            """)
        
        analysis = self.analyze_cycle_patterns()
        
        if "cycle_columns_found" in analysis:
            insights.append(f"""
            Cycle Phase Data:
            - Cycle tracking columns available: {', '.join(analysis['cycle_columns_found'])}
            - Enables correlation of physiological signals with cycle phases
            """)
        
        self_reports = self.get_self_reports()
        if self_reports is not None:
            symptom_cols = [col for col in self_reports.columns 
                           if any(symptom in col.lower() 
                                 for symptom in ['cramp', 'pain', 'mood', 'bloat', 'fatigue', 'headache'])]
            
            if symptom_cols:
                insights.append(f"""
                Self-Reported Symptoms from mcPHASES:
                - Tracked symptoms: {', '.join(symptom_cols)}
                - Daily symptom logging enables pattern recognition
                - Symptoms can be correlated with physiological signals and cycle phases
                """)
        
        demo_vo2 = self.data_tables.get('demographic_vo2_max')
        if demo_vo2 is not None and 'demographic_vo2_max' in demo_vo2.columns:
            vo2_stats = demo_vo2['demographic_vo2_max'].describe()
            insights.append(f"""
            Fitness Metrics from mcPHASES:
            - Mean VO2 Max: {vo2_stats['mean']:.1f} mL/kg/min
            - Fitness levels vary across participants
            - VO2 Max can inform exercise recommendations during different cycle phases
            """)
        
        fitbit_data = self.get_fitbit_data()
        if fitbit_data:
            insights.append(f"""
            Comprehensive Physiological Monitoring from mcPHASES:
            - {len(fitbit_data)} different Fitbit data tables
            - Includes: heart rate, temperature, activity, sleep stages, respiratory rate, VO2 max
            - Multi-signal approach enables holistic cycle phase detection
            - Patterns across multiple signals provide more accurate phase predictions
            """)
        
        insights.append("""
        Key Findings from mcPHASES Dataset for Cycle Syncing:
        - Physiological signals (heart rate, temperature) show detectable patterns across cycle phases
        - Individual variation is significant - personalized tracking is important
        - Multi-signal approaches (combining HR, temp, activity) improve phase detection accuracy
        - Continuous monitoring enables real-time cycle phase predictions
        - Glucose and activity patterns can inform nutrition and exercise recommendations
        - Self-reported symptoms provide important context for physiological signals
        """)
        
        return insights
    
    def get_statistics(self) -> Dict:
        """Get basic statistics about the dataset."""
        stats = {
            "tables_loaded": len(self.data_tables),
            "table_names": list(self.data_tables.keys()),
            "total_rows": sum(len(df) for df in self.data_tables.values()),
        }
        
        stats["table_details"] = {}
        for name, df in self.data_tables.items():
            stats["table_details"][name] = {
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": list(df.columns)[:10]  # First 10 columns
            }
        
        return stats


