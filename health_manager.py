import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
import pytz


class SmartHealthManager:
    def __init__(self, data_file="health_data.json"):
        self.data_file = data_file
        self.user_profile = {}
        self.health_metrics = []
        self.medications = []
        self.appointments = []
        self.symptoms = []
        self.load_data()
    
    def load_data(self):
        """Загрузка данных из файла"""
        if os.path.exists(self.data_file):
            with open(self.data_file) as f:
                data = json.load(f)
                self.user_profile = data.get("user_profile", {})
                self.health_metrics = data.get("health_metrics", [])
                self.medications = data.get("medications", [])
                self.appointments = data.get("appointments", [])
                self.symptoms = data.get("symptoms", [])

    def save_data(self):
        """Сохранение данных в файл"""
        data = {
            "user_profile": self.user_profile,
            "health_metrics": self.health_metrics,
            "medications": self.medications,
            "appointments": self.appointments,
            "symptoms": self.symptoms
        }
        with open(self.data_file, "w") as f:
            json.dump(data, f, indent=2)
    