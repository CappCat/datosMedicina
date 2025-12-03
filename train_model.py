#!/usr/bin/env python3
"""
Entrenamiento de modelo de clasificación para riesgo cardiovascular.

Uso:
  python train_model.py --csv cardio_train.csv --model model.joblib

Descripción:
  - Carga el CSV proporcionado.
  - Realiza preprocesamiento (separa presión arterial, calcula IMC, convierte edad a años, imputación, escalado).
  - Entrena un RandomForest con `class_weight='balanced'`.
  - Evalúa con conjunto de test y muestra métricas y la importancia de variables por permutación.
  - Guarda el pipeline (preprocesador + modelo) en disco.
"""
import argparse
import os
import sys
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance


def load_data(path: str) -> pd.DataFrame:
    # Intentar leer con detección simple de separador (coma o punto y coma)
    try:
        df = pd.read_csv(path)
        # si solo hay una columna grande probablemente es ';' separado
        if df.shape[1] == 1:
            df = pd.read_csv(path, sep=';')
    except Exception:
        # fallback a separator=';'
        df = pd.read_csv(path, sep=';')

    # Normalizar nombres de columnas: quitar espacios, minúsculas
    df.columns = [str(c).strip() for c in df.columns]

    # Mapeo de columnas comunes del dataset a los nombres esperados internamente
    col_map = {
        'age': 'Age',
        'gender': 'Gender',
        'height': 'Height',
        'weight': 'Weight',
        'ap_hi': 'Systolic',
        'ap_lo': 'Diastolic',
        'blood pressure': 'Blood Pressure',
        'cholesterol': 'Cholesterol',
        'gluc': 'Glucose',
        'glucose': 'Glucose',
        'smoke': 'Smoking',
        'smoking': 'Smoking',
        'alco': 'Alcohol Intake',
        'alcohol': 'Alcohol Intake',
        'alcohoL intake': 'Alcohol Intake',
        'active': 'Physical Activity',
        'physical activity': 'Physical Activity',
        'cardio': 'Cardio',
        'Cardio': 'Cardio',
    }

    # Apply mapping for any matching lowercase column names
    new_cols = {}
    for c in df.columns:
        key = c.strip().lower()
        if key in col_map:
            new_cols[c] = col_map[key]
    if new_cols:
        df = df.rename(columns=new_cols)

    return df


def split_blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    # 'Blood Pressure' puede ser '120/80' o ya venir como dos columnas.
    if 'Blood Pressure' in df.columns:
        bp = df['Blood Pressure'].astype(str).fillna('')
        syst = []
        dias = []
        for v in bp:
            if '/' in v:
                a, b = v.split('/', 1)
                try:
                    syst.append(float(a))
                except Exception:
                    syst.append(np.nan)
                try:
                    dias.append(float(b))
                except Exception:
                    dias.append(np.nan)
            else:
                # no hay '/', intentamos extraer dos números
                parts = v.split()
                if len(parts) >= 2:
                    try:
                        syst.append(float(parts[0]))
                    except Exception:
                        syst.append(np.nan)
                    try:
                        dias.append(float(parts[1]))
                    except Exception:
                        dias.append(np.nan)
                else:
                    syst.append(np.nan)
                    dias.append(np.nan)
        df['Systolic'] = syst
        df['Diastolic'] = dias
        df = df.drop(columns=['Blood Pressure'])
    # Si ya existen columnas `Systolic` o `Diastolic`, no tocar.
    return df


def prepare_features(df: pd.DataFrame, target_col: str = 'Cardio') -> Tuple[pd.DataFrame, pd.Series]:
    df = split_blood_pressure(df)

    # Edad en años (Age está en días según la descripción)
    if 'Age' in df.columns:
        df['age_years'] = df['Age'] / 365.25

    # IMC
    if 'Height' in df.columns and 'Weight' in df.columns:
        # Altura en cm -> m
        with np.errstate(divide='ignore', invalid='ignore'):
            df['BMI'] = df['Weight'] / ((df['Height'] / 100) ** 2)

    # Mapear Gender a 0/1 (1: femenino, 2: masculino según descripción)
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].map({1: 0, 2: 1}).fillna(df['Gender'])

    # Detectar la columna objetivo de forma insensible a mayúsculas
    if target_col not in df.columns:
        # buscar alternativa
        matches = [c for c in df.columns if c.strip().lower() == str(target_col).strip().lower()]
        if matches:
            target_col = matches[0]
        else:
            # buscar una columna que sea 'cardio' en cualquier forma
            matches2 = [c for c in df.columns if c.strip().lower() == 'cardio']
            if matches2:
                target_col = matches2[0]
    if target_col not in df.columns:
        raise ValueError(f"No se encontró la columna objetivo '{target_col}' en el dataset. Columnas disponibles: {list(df.columns)}")

    y = df[target_col].astype(int)

    feature_cols = []
    # Selección explícita de columnas (si existen)
    candidates = ['age_years', 'Gender', 'Height', 'Weight', 'BMI', 'Systolic', 'Diastolic',
                  'Cholesterol', 'Glucose', 'Smoking', 'Alcohol Intake', 'Physical Activity']
    for c in candidates:
        if c in df.columns:
            feature_cols.append(c)

    X = df[feature_cols].copy()
    return X, y


def build_pipeline(numeric_features, categorical_features, random_state=42):
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
    ], remainder='drop')

    clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=random_state, n_jobs=-1)

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', clf),
    ])

    return pipe


def evaluate_and_report(pipe, X_test, y_test, feature_names, threshold: float = 0.5):
    # predict with threshold (pipe may output probabilities)
    try:
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    except Exception:
        y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print('\nEvaluación sobre conjunto de validación:')
    print(f'Accuracy: {acc:.4f}')
    try:
        roc = roc_auc_score(y_test, y_proba)
        print(f'ROC AUC: {roc:.4f}')
    except Exception:
        print('ROC AUC: no disponible (predict_proba no soportado)')

    print('\nReporte de clasificación:')
    print(classification_report(y_test, y_pred, digits=4))
    cm = confusion_matrix(y_test, y_pred)
    print('\nMatriz de confusión:')
    print(cm)

    # Importancia por permutación (más fiable que feature_importances para correlaciones)
    print('\nCalculando importancia de variables por permutación (puede tardar)...')
    try:
        r = permutation_importance(pipe, X_test, y_test, n_repeats=10, random_state=0, n_jobs=-1)
        importances = r.importances_mean
        order = np.argsort(importances)[::-1]
        print('\nImportancia (perm):')
        for i in order:
            print(f"{feature_names[i]:30s}: {importances[i]:.6f}")
    except Exception as e:
        print('No fue posible calcular importancia por permutación:', e)
    return cm


def tune_threshold(pipe, X_practice, y_practice, min_recall=0.6):
    """Busca un umbral que reduzca falsos positivos manteniendo recall >= min_recall.

    Si no existe un umbral que cumpla min_recall, se retorna el umbral que maximiza F1.
    """
    try:
        y_proba = pipe.predict_proba(X_practice)[:, 1]
    except Exception:
        # No probabilidades disponibles
        return 0.5

    thresholds = np.linspace(0.0, 1.0, 101)
    best_thr = 0.5
    best_fp = None
    best_f1 = -1.0
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_practice, y_pred_t).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        if recall >= min_recall:
            if best_fp is None or fp < best_fp:
                best_fp = fp
                best_thr = t
        if f1 > best_f1:
            best_f1 = f1
            f1_thr = t

    if best_fp is None:
        # no threshold met min_recall; usar el que maximiza F1
        print(f'No se encontró umbral con recall >= {min_recall:.2f}; usando umbral que maximiza F1={best_f1:.3f}')
        return f1_thr
    print(f'Seleccionado umbral {best_thr:.3f} que minimiza FP manteniendo recall >= {min_recall:.2f} (FP={best_fp})')
    return best_thr


def main():
    parser = argparse.ArgumentParser(description='Entrena un modelo para predecir Cardiovascular (Cardio)')
    parser.add_argument('--csv', type=str, default='cardio_train.csv', help='Ruta al CSV de entrenamiento')
    parser.add_argument('--model', type=str, default='model.joblib', help='Ruta de salida para el modelo serializado')
    parser.add_argument('--target-column', type=str, default='Cardio', help='Nombre de la columna objetivo (por defecto: Cardio)')
    parser.add_argument('--test-size', type=float, default=0.2, help='Proporción para conjunto de test')
    parser.add_argument('--random-state', type=int, default=42, help='Seed')
    args = parser.parse_args()

    print(f'Cargando datos desde {args.csv}...')
    df = load_data(args.csv)

    print('Preparando features...')
    X, y = prepare_features(df, target_col=args.target_column)

    # separar columnas por tipo
    numeric_features = [c for c in X.columns if X[c].dtype.kind in 'fi' and c not in ['Gender', 'Cholesterol', 'Glucose', 'Smoking', 'Alcohol Intake', 'Physical Activity']]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    print(f'Features numéricas: {numeric_features}')
    print(f'Features categóricas: {categorical_features}')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)

    pipe = build_pipeline(numeric_features, categorical_features, random_state=args.random_state)

    print('Entrenando modelo...')
    pipe.fit(X_train, y_train)

    feature_names = numeric_features + categorical_features
    evaluate_and_report(pipe, X_test, y_test, feature_names)

    outdir = os.path.dirname(os.path.abspath(args.model))
    if outdir and not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
    joblib.dump(pipe, args.model)
    print(f'Pipeline guardado en {args.model}')


if __name__ == '__main__':
    main()
