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
    