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

    def setup_profile(self, name, age, gender, height, weight, blood_type, conditions=None):
        """Настройка профиля пользователя"""
        self.user_profile = {
            "name": name,
            "age": age,
            "gender": gender.lower(),
            "height": height,  # в см
            "initial_weight": weight,
            "current_weight": weight,
            "blood_type": blood_type,
            "conditions": conditions or [],
            "join_date": datetime.now().isoformat()
        }
        self.save_data()
        return self.user_profile
    
    def record_health_metric(self, metric_type, value, timestamp=None, notes=""):
        """Запись показателя здоровья"""
        timestamp = timestamp or datetime.now()
        
        # Проверка критических значений
        alert = self.check_metric_alert(metric_type, value)
        
        metric = {
            "type": metric_type,  # bp, hr, glucose, temp, weight, spo2, cholesterol
            "value": value,
            "timestamp": timestamp.isoformat(),
            "notes": notes,
            "alert": alert
        }
        
        # Обновляем текущий вес в профиле
        if metric_type == "weight":
            self.user_profile["current_weight"] = value
        
        self.health_metrics.append(metric)
        self.save_data()
        
        if alert:
            print(f"! ВНИМАНИЕ: {alert}")
            
        return metric

    def check_metric_alert(self, metric_type, value):
        """Проверка показателя на критические значения"""
        alerts = {
            "bp": {
                "condition": lambda v: v[0] > 140 or v[1] > 90 or v[0] < 90 or v[1] < 60,
                "message": "Критическое артериальное давление! Срочно обратитесь к врачу"
            },
            "hr": {
                "condition": lambda v: v > 100 or v < 50,
                "message": "Ненормальный пульс! Проконсультируйтесь с врачом"
            },
            "glucose": {
                "condition": lambda v: v > 140 or v < 70,
                "message": "Критический уровень сахара в крови!"
            },
            "temp": {
                "condition": lambda v: v > 38 or v < 35,
                "message": "Опасная температура тела!"
            },
            "spo2": {
                "condition": lambda v: v < 92,
                "message": "Низкий уровень кислорода в крови! Требуется медицинская помощь"
            },
            "cholesterol": {
                "condition": lambda v: v > 240,
                "message": "Высокий уровень холестерина! Необходима консультация врача"
            }
        }
        
        if metric_type in alerts:
            if alerts[metric_type]["condition"](value):
                return alerts[metric_type]["message"]
        
        return None

    def add_medication(self, name, dosage, frequency, start_date=None, end_date=None):
        """Добавление лекарства"""
        medication = {
            "name": name,
            "dosage": dosage,
            "frequency": frequency,  # daily, weekly, specific days
            "start_date": start_date or datetime.now().isoformat(),
            "end_date": end_date,
            "last_taken": None
        }
        self.medications.append(medication)
        self.save_data()
        return medication

    def log_medication(self, medication_name):
        """Логирование приема лекарства"""
        for med in self.medications:
            if med["name"].lower() == medication_name.lower():
                med["last_taken"] = datetime.now().isoformat()
                self.save_data()
                return med
        return None

    def schedule_appointment(self, provider, reason, date_time, location, notes=""):
        """Запись на прием"""
        appointment = {
            "provider": provider,
            "reason": reason,
            "date_time": date_time,
            "location": location,
            "notes": notes,
            "reminded": False
        }
        self.appointments.append(appointment)
        self.save_data()
        return appointment

    def log_symptom(self, symptom, severity, duration, notes=""):
        """Логирование симптома"""
        symptom_entry = {
            "symptom": symptom,
            "severity": severity,  # 1-10 scale
            "duration": duration,  # in minutes/hours/days
            "timestamp": datetime.now().isoformat(),
            "notes": notes
        }
        self.symptoms.append(symptom_entry)
        self.save_data()
        return symptom_entry

    def calculate_bmi(self):
        """Расчет индекса массы тела (BMI)"""
        weight = self.user_profile.get("current_weight", 70)
        height = self.user_profile.get("height", 170) / 100  # в метрах
        return weight / (height ** 2)
    
    def get_health_summary(self, days=30):
        """Получение сводки о здоровье"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Фильтрация данных за период
        period_metrics = [m for m in self.health_metrics 
                         if start_date <= datetime.fromisoformat(m["timestamp"]) <= end_date]
        
        # Анализ показателей
        summary = {
            "metrics_recorded": len(period_metrics),
            "alerts": sum(1 for m in period_metrics if m["alert"]),
            "avg_hr": None,
            "avg_bp": None,
            "bmi": self.calculate_bmi(),
            "bmi_category": self.get_bmi_category(),
            "symptoms": defaultdict(int)
        }
        
        # Расчет средних значений
        hr_values = [m["value"] for m in period_metrics if m["type"] == "hr"]
        if hr_values:
            summary["avg_hr"] = sum(hr_values) / len(hr_values)
        
        bp_values = [m["value"] for m in period_metrics if m["type"] == "bp"]
        if bp_values:
            systolic = [v[0] for v in bp_values]
            diastolic = [v[1] for v in bp_values]
            summary["avg_bp"] = (sum(systolic)/len(systolic), sum(diastolic)/len(diastolic))
        
        # Анализ симптомов
        period_symptoms = [s for s in self.symptoms 
                          if start_date <= datetime.fromisoformat(s["timestamp"]) <= end_date]
        for symptom in period_symptoms:
            summary["symptoms"][symptom["symptom"]] += 1
        
        return summary

    def get_bmi_category(self):
        """Классификация ИМТ"""
        bmi = self.calculate_bmi()
        if bmi < 18.5:
            return "Недостаточный вес"
        elif 18.5 <= bmi < 25:
            return "Нормальный вес"
        elif 25 <= bmi < 30:
            return "Избыточный вес"
        else:
            return "Ожирение"

    def detect_anomalies(self):
        """Обнаружение аномалий в показателях здоровья"""
        if not self.health_metrics:
            return []
        
        # Подготовка данных
        metrics_df = pd.DataFrame(self.health_metrics)
        
        # Фильтрация по типам показателей
        valid_types = ["hr", "glucose", "temp", "spo2", "cholesterol"]
        filtered = metrics_df[metrics_df["type"].isin(valid_types)].copy()
        
        if filtered.empty:
            return []
        
        # Преобразование значений
        filtered["value"] = pd.to_numeric(filtered["value"], errors='coerce')
        filtered.dropna(subset=["value"], inplace=True)
        
        # Нормализация данных
        scaler = StandardScaler()
        values = scaler.fit_transform(filtered[["value"]])
        
        # Обучение модели обнаружения аномалий
        model = IsolationForest(contamination=0.05, random_state=42)
        model.fit(values)
        
        # Предсказание аномалий
        anomalies = model.predict(values)
        filtered["anomaly"] = anomalies
        
        # Форматирование результатов
        anomaly_records = []
        for idx, row in filtered[filtered["anomaly"] == -1].iterrows():
            anomaly_records.append({
                "type": row["type"],
                "value": row["value"],
                "timestamp": row["timestamp"],
                "notes": row.get("notes", "")
            })
        
        return anomaly_records

    def get_health_trends(self, metric_type, days=90):
        """Анализ тенденций показателей здоровья"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Фильтрация данных
        period_metrics = [m for m in self.health_metrics 
                         if m["type"] == metric_type and 
                         start_date <= datetime.fromisoformat(m["timestamp"]) <= end_date]
        
        if not period_metrics:
            return {}
        
        # Создание DataFrame
        df = pd.DataFrame(period_metrics)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp').sort_index()
        
        # Ресемплирование по дням
        daily = df['value'].resample('D').mean().dropna()
        
        # Расчет скользящего среднего
        window_size = 7
        daily_smooth = daily.rolling(window=window_size).mean()
        
        # Расчет тренда
        x = np.arange(len(daily)).reshape(-1, 1)
        y = daily.values
        model = LinearRegression()
        model.fit(x, y)
        trend = model.predict(x)
        
        return {
            "dates": daily.index.strftime('%Y-%m-%d').tolist(),
            "values": daily.values.tolist(),
            "smooth": daily_smooth.values.tolist(),
            "trend": trend.tolist(),
            "trend_slope": model.coef_[0],
            "trend_intercept": model.intercept_
        }

    def generate_health_report(self):
        """Генерация отчета о здоровье"""
        summary = self.get_health_summary(90)
        trends = {
            "weight": self.get_health_trends("weight", 180),
            "hr": self.get_health_trends("hr", 90),
            "bp": self.get_health_trends("bp", 90)
        }
        
        anomalies = self.detect_anomalies()
        
        report = f"Отчет о здоровье: {self.user_profile['name']}\n"
        report += "=" * 60 + "\n"
        report += f"Дата отчета: {datetime.now().date().isoformat()}\n"
        report += f"Возраст: {self.user_profile['age']} лет\n"
        report += f"ИМТ: {summary['bmi']:.1f} ({summary['bmi_category']})\n"
        
        if summary['avg_hr']:
            report += f"Средний пульс: {summary['avg_hr']:.0f} уд/мин\n"
        if summary['avg_bp']:
            report += f"Среднее давление: {summary['avg_bp'][0]:.0f}/{summary['avg_bp'][1]:.0f} мм рт.ст.\n"
        
        report += f"\nЗафиксировано симптомов: {sum(summary['symptoms'].values())}\n"
        for symptom, count in summary['symptoms'].items():
            report += f"- {symptom}: {count} раз\n"
        
        report += f"\nОбнаружено аномалий: {len(anomalies)}\n"
        for i, anomaly in enumerate(anomalies[:3], 1):
            report += f"{i}. {anomaly['type']}: {anomaly['value']} ({anomaly['timestamp'][:10]})\n"
        
        report += "\nРекомендации:\n"
        report += self.get_health_recommendations()
        
        return report

    def get_health_recommendations(self):
        """Получение персонализированных рекомендаций"""
        recommendations = []
        summary = self.get_health_summary(90)
        
        # Рекомендации на основе ИМТ
        bmi_category = summary["bmi_category"]
        if bmi_category == "Недостаточный вес":
            recommendations.append("Увеличьте калорийность питания. Проконсультируйтесь с диетологом.")
        elif bmi_category in ["Избыточный вес", "Ожирение"]:
            recommendations.append("Рассмотрите возможность снижения веса. Увеличьте физическую активность.")
        
        # Рекомендации на основе симптомов
        if "головная боль" in summary["symptoms"] and summary["symptoms"]["головная боль"] > 5:
            recommendations.append("Частые головные боли. Рекомендуется консультация невролога.")
        
        # Рекомендации на основе давления
        if summary.get("avg_bp"):
            systolic, diastolic = summary["avg_bp"]
            if systolic >= 130 or diastolic >= 85:
                recommendations.append("Повышенное артериальное давление. Снизьте потребление соли и контролируйте стресс.")
        
        # Общие рекомендации
        if not recommendations:
            recommendations.append("Ваши основные показатели здоровья в норме. Продолжайте вести здоровый образ жизни.")
        
        # Добавляем рекомендации по обследованиям
        age = self.user_profile.get("age", 30)
        if age >= 40:
            recommendations.append("Рекомендуется ежегодное профилактическое обследование.")
        if age >= 50:
            recommendations.append("Пройдите колоноскопию в рамках скрининга рака толстой кишки.")
        
        return "\n".join(f"- {rec}" for rec in recommendations)
    
    def plot_health_trends(self, metric_type, days=90):
        """Визуализация тенденций показателей здоровья"""
        trends = self.get_health_trends(metric_type, days)
        if not trends or not trends.get("dates"):
            print(f"Недостаточно данных для {metric_type}")
            return
        
        # Подготовка данных
        dates = pd.to_datetime(trends["dates"])
        values = trends["values"]
        smooth = trends["smooth"]
        trend_line = trends["trend"]
        
        # Определение меток и заголовков
        titles = {
            "hr": "Пульс (уд/мин)",
            "bp": "Артериальное давление (мм рт.ст.)",
            "glucose": "Уровень глюкозы (мг/дл)",
            "temp": "Температура тела (°C)",
            "weight": "Вес (кг)",
            "spo2": "Сатурация кислорода (%)",
            "cholesterol": "Холестерин (мг/дл)"
        }
        
        # Создание графика
        plt.figure(figsize=(12, 6))
        plt.plot(dates, values, 'o-', color='lightblue', alpha=0.5, label='Измерения')
        
        if any(smooth):
            plt.plot(dates, smooth, 'b-', linewidth=2, label=f'Среднее ({len(smooth)} дней)')
        
        plt.plot(dates, trend_line, 'r--', linewidth=2, label='Тренд')
        
        # Добавление критических зон
        if metric_type == "hr":
            plt.axhline(y=100, color='r', linestyle='--', alpha=0.3)
            plt.axhline(y=50, color='r', linestyle='--', alpha=0.3)
            plt.fill_between(dates, 50, 100, color='green', alpha=0.1)
        elif metric_type == "bp":
            plt.axhline(y=140, color='r', linestyle='--', alpha=0.3)
            plt.axhline(y=90, color='r', linestyle='--', alpha=0.3)
        
        plt.title(f"Тенденции показателя: {titles.get(metric_type, metric_type)}")
        plt.xlabel("Дата")
        plt.ylabel(titles.get(metric_type, metric_type))
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    def plot_correlation_matrix(self):
        """Визуализация корреляции показателей здоровья"""
        if not self.health_metrics:
            print("Недостаточно данных")
            return
        
        # Создание DataFrame
        df = pd.DataFrame(self.health_metrics)
        
        # Фильтрация числовых показателей
        numeric_metrics = df[df['type'].isin(['hr', 'glucose', 'temp', 'weight', 'spo2', 'cholesterol'])].copy()
        numeric_metrics['value'] = pd.to_numeric(numeric_metrics['value'])
        
        if numeric_metrics.empty:
            print("Нет числовых данных для анализа")
            return
        
        # Преобразование в широкий формат
        pivot_df = numeric_metrics.pivot_table(index='timestamp', columns='type', values='value', aggfunc='mean')
        pivot_df = pivot_df.dropna()
        
        if len(pivot_df) < 5:
            print("Недостаточно точек данных для корреляции")
            return
        
        # Расчет корреляции
        corr = pivot_df.corr()
        
        # Визуализация
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
        plt.title("Корреляция показателей здоровья")
        plt.tight_layout()
        plt.show()

    def check_reminders(self):
        """Проверка напоминаний"""
        now = datetime.now()
        reminders = []
        
        # Проверка приема лекарств
        for med in self.medications:
            if med["last_taken"]:
                last_taken = datetime.fromisoformat(med["last_taken"])
                if med["frequency"] == "daily" and (now - last_taken) > timedelta(hours=22):
                    reminders.append(f"Принять {med['name']} ({med['dosage']})")
            else:
                start_date = datetime.fromisoformat(med["start_date"])
                if now > start_date:
                    reminders.append(f"Принять {med['name']} ({med['dosage']})")
        
        # Проверка предстоящих приемов
        for appointment in self.appointments:
            appt_time = datetime.fromisoformat(appointment["date_time"])
            if not appointment["reminded"] and (appt_time - now) < timedelta(hours=48):
                reminders.append(f"Предстоящий прием у {appointment['provider']} в {appt_time.strftime('%d.%m %H:%M')}")
                appointment["reminded"] = True
                self.save_data()
        
        return reminders


# Пример использования
if __name__ == "__main__":
    health_manager = SmartHealthManager()
    
    # Настройка профиля
    if not health_manager.user_profile:
        health_manager.setup_profile("Мария", 45, "female", 165, 68, "A+", ["гипертония"])
    
    # Запись показателей здоровья
    health_manager.record_health_metric("bp", [130, 85], notes="После завтрака")
    health_manager.record_health_metric("hr", 72)
    health_manager.record_health_metric("weight", 67.5)
    health_manager.record_health_metric("glucose", 105)
    
    # Критическое значение для демонстрации
    health_manager.record_health_metric("bp", [155, 95])
    
    # Лекарства
    health_manager.add_medication("Лизиноприл", "10 мг", "daily")
    
    # Симптомы
    health_manager.log_symptom("головная боль", 5, "2 часа", "После работы")
    
    # Приемы
    next_week = (datetime.now() + timedelta(days=5)).isoformat()
    health_manager.schedule_appointment("Кардиолог", "Контроль давления", next_week, "Поликлиника №5")
    
    # Получение сводки
    summary = health_manager.get_health_summary()
    print(f"Сводка за последние 30 дней:")
    print(f"- Записей показателей: {summary['metrics_recorded']}")
    print(f"- Предупреждений: {summary['alerts']}")
    print(f"- ИМТ: {summary['bmi']:.1f} ({summary['bmi_category']})")
    
    # Аномалии
    anomalies = health_manager.detect_anomalies()
    print(f"\nОбнаружено аномалий: {len(anomalies)}")
    
    # Отчет
    print("\n" + health_manager.generate_health_report())
    
    # Напоминания
    reminders = health_manager.check_reminders()
    if reminders:
        print("\nНапоминания:")
        for reminder in reminders:
            print(f"- {reminder}")
    
    # Визуализация
    health_manager.plot_health_trends("weight", 180)
    health_manager.plot_health_trends("hr")
    health_manager.plot_correlation_matrix()