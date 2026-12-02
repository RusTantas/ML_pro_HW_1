"""Препроцессинг сырых признаков машины в матрицу для Ridge.

Класс нужен для того, чтобы в `models/model.pkl` лежал один объект:
на вход сырой DataFrame (как из CSV или из формы Streamlit), на выходе цена.
Логика ровно та же, что в ноутбуке (Задания 4, 20 и 24).
"""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUM_FEATURES = ['year', 'km_driven', 'mileage', 'engine',
                'max_power', 'torque', 'max_torque_rpm', 'seats']

ENGINEERED = ['age', 'year2', 'power_per_cc', 'torque_per_cc', 'power_per_torque',
              'log_km', 'owner_num', 'is_dealer', 'is_auto', 'is_diesel']

OWNER_MAP = {'Test Drive Car': 0, 'First Owner': 1, 'Second Owner': 2,
             'Third Owner': 3, 'Fourth & Above Owner': 4}


def parse_torque(value):
    """'190Nm@ 2000rpm' -> (190.0, 2000.0); '22.4 kgm at 1750-2750rpm' -> (219.7, 1750.0)."""
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(',', '')
    k = 9.80665 if 'kgm' in text else 1.0
    parts = re.split(r'@|\bat\b|/', text)
    number = re.search(r'\d+(?:\.\d+)?', parts[0])
    torque = float(number.group()) * k if number else np.nan
    rpm = re.search(r'\d+', parts[1]) if len(parts) > 1 else None
    return torque, float(rpm.group()) if rpm else np.nan


class CarFeatures(BaseEstimator, TransformerMixin):
    """Сырые колонки -> числовая матрица фиксированной ширины."""

    def fit(self, X, y=None):
        parsed = self._parse(X)
        self.medians_ = {col: float(parsed[col].median()) for col in NUM_FEATURES}
        brands = X['name'].astype(str).str.split().str[0]
        self.brand_levels_ = sorted(brands.unique())
        # первый бренд выкидываем, чтобы не было мультиколлинеарности (drop='first')
        self.feature_names_ = (NUM_FEATURES + ENGINEERED
                               + [f'brand_{b}' for b in self.brand_levels_[1:]])
        return self

    def transform(self, X):
        parsed = self._parse(X)
        for col in NUM_FEATURES:
            parsed[col] = parsed[col].fillna(self.medians_[col])

        features = self._add_features(parsed)

        brands = X['name'].astype(str).str.split().str[0]
        for level in self.brand_levels_[1:]:
            features[f'brand_{level}'] = (brands == level).astype(float)

        return features[self.feature_names_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)

    @staticmethod
    def _parse(X):
        data = X.copy()
        data['mileage'] = pd.to_numeric(
            data['mileage'].astype(str).str.replace('km/kg', '').str.replace('kmpl', '').str.strip(),
            errors='coerce')
        data['engine'] = pd.to_numeric(
            data['engine'].astype(str).str.replace('CC', '').str.strip(), errors='coerce')
        data['max_power'] = pd.to_numeric(
            data['max_power'].astype(str).str.replace('bhp', '').str.strip(), errors='coerce')

        parsed = data['torque'].apply(parse_torque)
        data['torque'] = [v[0] for v in parsed]
        data['max_torque_rpm'] = [v[1] for v in parsed]
        data['seats'] = pd.to_numeric(data['seats'], errors='coerce')
        return data

    @staticmethod
    def _add_features(data):
        data = data.copy()
        data['age'] = 2020 - data['year']
        data['year2'] = (data['year'] - 2010) ** 2

        engine = data['engine'].replace(0, np.nan)
        data['power_per_cc'] = data['max_power'] / engine
        data['torque_per_cc'] = data['torque'] / engine
        data['power_per_torque'] = data['max_power'] / data['torque'].replace(0, np.nan)

        data['log_km'] = np.log1p(data['km_driven'])
        data['owner_num'] = data['owner'].map(OWNER_MAP).fillna(1).astype(int)
        data['is_dealer'] = (data['seller_type'] != 'Individual').astype(int)
        data['is_auto'] = (data['transmission'] == 'Automatic').astype(int)
        data['is_diesel'] = (data['fuel'] == 'Diesel').astype(int)
        return data
