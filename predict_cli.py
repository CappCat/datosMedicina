#!/usr/bin/env python3
"""
Interfaz CLI interactiva para predecir riesgo cardiovascular usando `model.joblib`.

Ejemplo:
  python predict_cli.py --model model.joblib

El script pedirá por consola los campos relevantes y devolverá la probabilidad, la predicción
binaria (0/1) y un nivel de riesgo (Low/Medium/High). Permite ingresar valores vacíos para omitir
datos y confiar en la imputación del pipeline.
"""
import argparse
import sys
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd


def ask(prompt: str, cast: Any = float, allowed=None):
    while True:
        val = input(prompt).strip()
        if val == '':
            return np.nan
        try:
            v = cast(val)
            if allowed is not None and v not in allowed:
                print(f'Valor no válido. Valores permitidos: {allowed}')
                continue
            return v
        except Exception:
            print('Entrada inválida, inténtalo de nuevo.')


def build_row_from_input() -> Dict[str, Any]:
    print('\nIntroduce los datos del paciente. Pulsa Enter para dejar en blanco (imputación).')
    # Age is in days according to dataset
    Age = ask('Age (días): ', cast=int)
    Gender = ask('Gender (1=femenino, 2=masculino): ', cast=int, allowed=[1, 2])
    Height = ask('Height (cm): ', cast=float)
    Weight = ask('Weight (kg): ', cast=float)
    Systolic = ask('Systolic (ap_hi) mmHg: ', cast=float)
    Diastolic = ask('Diastolic (ap_lo) mmHg: ', cast=float)
    Cholesterol = ask('Cholesterol (1=normal,2=above,3=well above): ', cast=int, allowed=[1,2,3])
    Glucose = ask('Glucose (1=normal,2=above,3=well above): ', cast=int, allowed=[1,2,3])
    Smoking = ask('Smoking (0=no,1=yes): ', cast=int, allowed=[0,1])
    Alcohol = ask('Alcohol Intake (0=no,1=yes): ', cast=int, allowed=[0,1])
    Active = ask('Physical Activity (0=no,1=yes): ', cast=int, allowed=[0,1])

    # Map inputs to feature columns used in training
    # Training features: ['age_years','Gender','Height','Weight','BMI','Systolic','Diastolic','Cholesterol','Glucose','Smoking','Alcohol Intake','Physical Activity']
    row = {}
    row['Age'] = Age
    # Map Gender: original mapping used in training was {1:0, 2:1}
    if np.isnan(Gender):
        row['Gender'] = np.nan
    else:
        row['Gender'] = 0 if Gender == 1 else 1
    row['Height'] = Height
    row['Weight'] = Weight
    row['Systolic'] = Systolic
    row['Diastolic'] = Diastolic
    row['Cholesterol'] = Cholesterol
    row['Glucose'] = Glucose
    row['Smoking'] = Smoking
    row['Alcohol Intake'] = Alcohol
    row['Physical Activity'] = Active

    # Derived features
    if not np.isnan(Age):
        row['age_years'] = Age / 365.25
    else:
        row['age_years'] = np.nan

    if not (np.isnan(Height) or np.isnan(Weight)):
        with np.errstate(divide='ignore', invalid='ignore'):
            row['BMI'] = Weight / ((Height / 100) ** 2)
    else:
        row['BMI'] = np.nan

    return row


def risk_level_from_proba(p: float, threshold: float) -> str:
    if p >= threshold:
        return 'High'
    elif p >= max(0.5 * threshold, 0.1):
        return 'Medium'
    else:
        return 'Low'


def summarize_risk_factors(row: Dict[str, Any]) -> str:
    factors = []
    try:
        if not np.isnan(row.get('BMI', np.nan)) and row['BMI'] >= 30:
            factors.append('High BMI (>=30)')
    except Exception:
        pass
    try:
        if not np.isnan(row.get('Systolic', np.nan)) and row['Systolic'] >= 140:
            factors.append('High systolic BP (>=140)')
    except Exception:
        pass
    try:
        if row.get('Cholesterol') in (2, 3):
            factors.append('Elevated cholesterol')
    except Exception:
        pass
    try:
        if row.get('Glucose') in (2, 3):
            factors.append('Elevated glucose')
    except Exception:
        pass
    try:
        if row.get('Smoking') == 1:
            factors.append('Smoking')
    except Exception:
        pass
    try:
        if row.get('Alcohol Intake') == 1:
            factors.append('Alcohol intake')
    except Exception:
        pass
    try:
        if row.get('Physical Activity') == 0:
            factors.append('Low physical activity')
    except Exception:
        pass

    return ', '.join(factors) if factors else 'No major flagged risk factors from inputs.'


def main():
    parser = argparse.ArgumentParser(description='CLI interactivo para predecir riesgo cardiovascular')
    parser.add_argument('--model', type=str, default='model.joblib', help='Archivo joblib con pipeline y umbral')
    args = parser.parse_args()

    print(f'Cargando modelo desde {args.model}...')
    obj = joblib.load(args.model)
    if isinstance(obj, dict) and 'pipeline' in obj:
        pipeline = obj['pipeline']
        saved_threshold = obj.get('threshold', None)
    else:
        pipeline = obj
        saved_threshold = None

    threshold = saved_threshold if saved_threshold is not None else 0.5
    print(f'Umbral usado: {threshold}\n')

    print('Interfaz interactiva. Escribe "q" en cualquier momento para salir.')
    while True:
        try:
            row = build_row_from_input()
        except KeyboardInterrupt:
            print('\nSaliendo...')
            sys.exit(0)

        # construir DataFrame con las columnas en el orden usado por el preprocesador
        cols = ['age_years', 'Gender', 'Height', 'Weight', 'BMI', 'Systolic', 'Diastolic',
                'Cholesterol', 'Glucose', 'Smoking', 'Alcohol Intake', 'Physical Activity']
        X = pd.DataFrame([{c: row.get(c, np.nan) for c in cols}])

        try:
            proba = pipeline.predict_proba(X)[:, 1][0]
            pred = int(proba >= threshold)
        except Exception:
            pred = int(pipeline.predict(X)[0])
            # try to get a rough proba
            try:
                proba = float(pipeline.predict_proba(X)[:, 1][0])
            except Exception:
                proba = float(pred)

        level = risk_level_from_proba(proba, threshold)
        factors = summarize_risk_factors(row)

        print('\n--- Resultado ---')
        print(f'Probabilidad de enfermedad cardiovascular: {proba:.3f}')
        print(f'Predicción binaria (0=no,1=yes): {pred}')
        print(f'Nivel de riesgo: {level}')
        print(f'Factores relevantes detectados: {factors}')
        print('-----------------\n')

        cont = input('¿Deseas ingresar otro paciente? (y/n): ').strip().lower()
        if cont not in ('y', 'yes'):
            print('Fin.')
            break


if __name__ == '__main__':
    main()
