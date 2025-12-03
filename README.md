# Entrenamiento de modelo para riesgo cardiovascular

Este repositorio contiene un script para entrenar un modelo de clasificación (RandomForest) que predice el riesgo de enfermedad cardiovascular a partir del dataset `cardio_train.csv`.

Archivos:

-   `train_model.py`: script principal para preprocesar, entrenar, evaluar y guardar el pipeline.
-   `requirements.txt`: dependencias necesarias.

Instrucciones rápidas:

1.  Crear y activar un entorno virtual (opcional pero recomendado):

```powershell
python -m venv .venv..venvScriptsActivate.ps1
```

2.  Instalar dependencias:

```powershell
pip install -r requirements.txt
```

3.  Ejecutar entrenamiento (asumiendo `cardio_train.csv` en la carpeta actual):

```powershell
python train_model.py --csv cardio_train.csv --model model.joblib
```

Resultados generados por el script:

-   Métricas en `stdout`: accuracy, ROC AUC, reporte de clasificación, matriz de confusión.
-   Importancia de variables por permutación.
-   Archivo `model.joblib` con el pipeline (preprocesador + clasificador).

**Instrucciones para inferencia (predicciones)**

-   **Batch (CSV) - `predict_model.py`:** procesa un CSV completo y guarda predicciones.
    
    -   Uso:
        
        ```powershell
        python predict_model.py --model model.joblib --input cardio_train.csv --output predictions.csv
        ```
        
    -   Qué hace:
        
        -   Carga `model.joblib` (puede ser un `dict` con claves `pipeline` y `threshold`, o sólo el pipeline).
        -   Normaliza columnas, calcula `age_years` y `BMI`, separa presión arterial si aplica.
        -   Calcula `risk_proba`, `pred_label` y `risk_level` y guarda `predictions.csv`.
        -   Guarda `feature_importances.csv` si el clasificador provee `feature_importances_`.
-   **Interactivo (CLI) - `predict_cli.py`:** ingresa datos de un paciente por consola y obtiene predicción inmediata.
    
    -   Uso:
        
        ```powershell
        python predict_cli.py --model model.joblib
        ```
        
    -   El script pedirá campos como `Age` (días), `Gender` (1=femenino,2=masculino), `Height` (cm), `Weight` (kg), `Systolic`, `Diastolic`, `Cholesterol`, `Glucose`, `Smoking`, `Alcohol Intake` y `Physical Activity`.
        
    -   Pulsa Enter para dejar un campo en blanco y usar imputación.
        
    -   Devuelve: probabilidad estimada, predicción binaria y nivel de riesgo (Low/Medium/High) y factores de riesgo detectados.
        

Notas y recomendaciones:

-   El script convierte `Age` (días) a años y calcula `BMI` a partir de `Height` y `Weight`.
-   Si la columna `Blood Pressure` viene como texto `"120/80"`, el script la separa en `Systolic` y `Diastolic`.