from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Union
import warnings
warnings.filterwarnings('ignore')

# Cargar ambos modelos exportados
try:
    # Modelo 1: Nivel de Hábito Financiero
    with open('best_model_complete.pkl', 'rb') as f:
        model_info_1 = pickle.load(f)
    
    model_1 = model_info_1['model']
    label_encoder_1 = model_info_1['label_encoder']
    feature_names_1 = model_info_1['feature_names']
    classes_1 = model_info_1['classes']
    print(f"Modelo 1 (Hábitos Financieros) cargado exitosamente. Accuracy: {model_info_1['accuracy']:.4f}")
    
    # Modelo 2: Propensión al Ahorro
    with open('best_model_propension_ahorro.pkl', 'rb') as f:
        model_info_2 = pickle.load(f)
    
    model_2 = model_info_2['model']
    label_encoder_2 = model_info_2['label_encoder']
    feature_names_2 = model_info_2['feature_names']
    classes_2 = model_info_2['classes']
    print(f"Modelo 2 (Propensión al Ahorro) cargado exitosamente. Accuracy: {model_info_2['accuracy']:.4f}")
    
    models_loaded = True
except Exception as e:
    print(f"Error cargando los modelos: {e}")
    models_loaded = False
    model_1 = model_2 = None

app = FastAPI(
    title="API Predicción de Hábitos Financieros",
    description="API para predecir el nivel de hábito financiero y propensión al ahorro basado en características del usuario",
    version="2.0.0"
)

# Definir las opciones válidas para cada campo categórico
GENERO_OPTIONS = ["M", "F", "Otro"]
EDUCACION_OPTIONS = [
    "Primaria completa", "Secundaria completa", "Cursando técnica", 
    "Técnica trunca", "Técnica completa", "Cursando universitaria", 
    "Universitaria trunca", "Universitaria completa"
]

# Mapeo de escalas de frecuencia
FRECUENCIA_MAP = {
    0: "NUNCA",
    1: "CASI NUNCA", 
    2: "ALGUNAS VECES",
    3: "FRECUENTE",
    4: "MUY FRECUENTE"
}

# Mapeo de niveles de resultado para Modelo 1 (Hábitos Financieros)
NIVEL_HABITO_MAP = {
    1: "Muy bajo nivel de hábito financiero - Se recomienda mejorar la planificación financiera",
    2: "Bajo nivel de hábito financiero - Es necesario desarrollar mejores hábitos",
    3: "Nivel medio de hábito financiero - Hay oportunidades de mejora",
    4: "Buen nivel de hábito financiero - Mantener y optimizar las prácticas actuales",
    5: "Excelente nivel de hábito financiero - Muy buena gestión financiera"
}

# Mapeo de niveles de resultado para Modelo 2 (Propensión al Ahorro)
PROPENSION_AHORRO_MAP = {
    0: "Baja propensión al ahorro - Se recomienda desarrollar hábitos de ahorro",
    1: "Alta propensión al ahorro - Excelente capacidad de ahorro"
}

class PredictionInput(BaseModel):
    edad: int = Field(..., ge=18, le=100, description="Edad entre 18 y 100 años", example=25)
    ingreso_mensual: float = Field(..., ge=500, le=50000, description="Ingreso mensual entre 500 y 50000", example=3500)
    ahorro_mensual: float = Field(..., ge=0, description="Monto de ahorro mensual", example=200)
    endeudamiento_mensual: float = Field(..., ge=0, description="Monto de endeudamiento mensual", example=300) 
    monto_ocio: float = Field(..., ge=0, description="Monto destinado al ocio", example=150)
    numero_tarjetas: int = Field(..., ge=0, le=10, description="Número de tarjetas de crédito (0-10)", example=2)
    presupuesta_gastos: int = Field(..., ge=0, le=4, description="Frecuencia de presupuesto (0=Nunca, 4=Muy frecuente)", example=2)
    frecuencia_tarjeta: int = Field(..., ge=0, le=4, description="Frecuencia uso tarjeta (0=Nunca, 4=Muy frecuente)", example=3)
    pago_minimo: int = Field(..., ge=0, le=4, description="Frecuencia pago mínimo (0=Nunca, 4=Muy frecuente)", example=1)
    genero: str = Field(..., description="Género: M (Masculino), F (Femenino), Otro", example="M")
    nivel_educacion: str = Field(..., description="Nivel de educación: Primaria completa, Secundaria completa, Cursando técnica, Técnica trunca, Técnica completa, Cursando universitaria, Universitaria trunca, Universitaria completa", example="Universitaria completa")
    
    @validator('genero')
    def validate_genero(cls, v):
        if v not in GENERO_OPTIONS:
            raise ValueError(f'Género debe ser uno de: {GENERO_OPTIONS}')
        return v
    
    @validator('nivel_educacion')
    def validate_educacion(cls, v):
        if v not in EDUCACION_OPTIONS:
            raise ValueError(f'Nivel de educación debe ser uno de: {EDUCACION_OPTIONS}')
        return v
    
    @validator('presupuesta_gastos', 'frecuencia_tarjeta', 'pago_minimo')
    def validate_frequency_scale(cls, v):
        if v not in range(0, 5):
            raise ValueError('Los valores de frecuencia deben estar entre 0 y 4')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "edad": 25,
                "ingreso_mensual": 3500,
                "ahorro_mensual": 200,
                "endeudamiento_mensual": 300,
                "monto_ocio": 150,
                "numero_tarjetas": 2,
                "presupuesta_gastos": 2,
                "frecuencia_tarjeta": 3,
                "pago_minimo": 1,
                "genero": "M",
                "nivel_educacion": "Universitaria completa"
            }
        }

class PredictionOutputHabito(BaseModel):
    clasificacion: str = Field(..., description="Nivel de hábito financiero (1-5)", example="3")
    confianza: float = Field(..., description="Confianza de la predicción en porcentaje", example=68.22)
    probabilidades: Dict[str, float] = Field(..., description="Probabilidades para cada nivel")
    interpretacion: str = Field(..., description="Interpretación del resultado")
    timestamp: str = Field(..., description="Timestamp de la predicción")
    
    class Config:
        schema_extra = {
            "example": {
                "clasificacion": "3",
                "confianza": 68.22,
                "probabilidades": {
                    "Nivel_1": 10.15,
                    "Nivel_2": 19.12,
                    "Nivel_3": 68.22,
                    "Nivel_4": 2.51,
                    "Nivel_5": 0.0
                },
                "interpretacion": "Nivel medio de hábito financiero - Hay oportunidades de mejora (Confianza: 68.2%)",
                "timestamp": "2025-09-05T10:36:15.177817"
            }
        }

class PredictionOutputPropension(BaseModel):
    clasificacion: str = Field(..., description="Propensión al ahorro (0=Baja, 1=Alta)", example="1")
    confianza: float = Field(..., description="Confianza de la predicción en porcentaje", example=85.5)
    probabilidades: Dict[str, float] = Field(..., description="Probabilidades para cada nivel")
    interpretacion: str = Field(..., description="Interpretación del resultado")
    timestamp: str = Field(..., description="Timestamp de la predicción")
    
    class Config:
        schema_extra = {
            "example": {
                "clasificacion": "1",
                "confianza": 85.5,
                "probabilidades": {
                    "Propension_0": 14.5,
                    "Propension_1": 85.5
                },
                "interpretacion": "Alta propensión al ahorro - Excelente capacidad de ahorro (Confianza: 85.5%)",
                "timestamp": "2025-09-05T10:36:15.177817"
            }
        }

def preprocess_input(input_data: PredictionInput, feature_names: list) -> pd.DataFrame:
    """Preprocesa los datos de entrada para que coincidan con el formato del modelo"""
    
    # Crear dataframe con los datos base usando los nombres exactos del modelo
    data = {
        'Edad': [input_data.edad],
        'Ingreso mensual aproximado': [input_data.ingreso_mensual],
        'Ahorro mensual aproximado': [input_data.ahorro_mensual],
        'Endeudamiento mensual aproximado': [input_data.endeudamiento_mensual],
        'Presupuesta sus gastos regularmente': [input_data.presupuesta_gastos],
        'Frecuencia de uso de tarjeta de crédito': [input_data.frecuencia_tarjeta],
        'Monto destinado al ocio mensual aproximado': [input_data.monto_ocio],
        'Número de tarjetas de crédito': [input_data.numero_tarjetas],
        'Suele pagar solo el monto mínimo de la tarjeta': [input_data.pago_minimo]
    }
    
    df = pd.DataFrame(data)
    
    # Crear variables dummy para género (basado en los nombres reales del modelo)
    # Gen_Masculino y Gen_Otro son las columnas que existen
    if input_data.genero == 'M':
        df['Gen_Masculino'] = True
        df['Gen_Otro'] = False
    elif input_data.genero == 'Otro':
        df['Gen_Masculino'] = False
        df['Gen_Otro'] = True
    else:  # F (femenino es la categoría base)
        df['Gen_Masculino'] = False
        df['Gen_Otro'] = False
    
    # Crear variables dummy para educación (inicializar todas en False)
    education_columns = [
        'Edu_Cursando universitaria',
        'Edu_Primaria completa', 
        'Edu_Secundaria completa',
        'Edu_Técnica completa',
        'Edu_Técnica trunca',
        'Edu_Universitaria completa',
        'Edu_Universitaria trunca'
    ]
    
    # Inicializar todas las columnas de educación en False
    for col in education_columns:
        df[col] = False
    
    # Mapeo de educación a variables dummy
    education_mapping = {
        'Cursando universitaria': 'Edu_Cursando universitaria',
        'Primaria completa': 'Edu_Primaria completa',
        'Secundaria completa': 'Edu_Secundaria completa',
        'Técnica completa': 'Edu_Técnica completa',
        'Técnica trunca': 'Edu_Técnica trunca',
        'Universitaria completa': 'Edu_Universitaria completa',
        'Universitaria trunca': 'Edu_Universitaria trunca'
    }
    
    # Activar la columna correspondiente
    if input_data.nivel_educacion in education_mapping:
        df[education_mapping[input_data.nivel_educacion]] = True
    
    # Reordenar las columnas para que coincidan exactamente con el modelo
    expected_columns = feature_names
    df = df.reindex(columns=expected_columns, fill_value=False)
    
    return df

@app.get("/")
async def root():
    return {
        "message": "API de Predicción de Hábitos Financieros",
        "version": "2.0.0",
        "status": "activo",
        "modelos": {
            "modelo1": "Nivel de Hábito Financiero",
            "modelo2": "Propensión al Ahorro"
        },
        "models_loaded": models_loaded,
        "endpoints": [
            "/modelo1/predict - Predicción de Nivel de Hábito Financiero",
            "/modelo2/predict - Predicción de Propensión al Ahorro",
            "/modelo1/info - Información del Modelo 1",
            "/modelo2/info - Información del Modelo 2"
        ]
    }

@app.get("/modelo1/info")
async def model1_info():
    if not models_loaded or model_1 is None:
        raise HTTPException(status_code=500, detail="Modelo 1 no cargado")
    
    return {
        "modelo": "Nivel de Hábito Financiero",
        "model_type": model_info_1['model_type'],
        "accuracy": model_info_1['accuracy'],
        "cross_validation_accuracy": model_info_1['cross_val_mean'],
        "features": feature_names_1,
        "classes": classes_1,
        "export_date": model_info_1['export_date']
    }

@app.get("/modelo2/info")
async def model2_info():
    if not models_loaded or model_2 is None:
        raise HTTPException(status_code=500, detail="Modelo 2 no cargado")
    
    return {
        "modelo": "Propensión al Ahorro",
        "model_type": model_info_2['model_type'],
        "accuracy": model_info_2['accuracy'],
        "cross_validation_accuracy": model_info_2['cross_val_mean'],
        "features": feature_names_2,
        "classes": classes_2,
        "export_date": model_info_2['export_date']
    }

@app.post("/modelo1/predict", response_model=PredictionOutputHabito)
async def predict_habito(input_data: PredictionInput):
    if not models_loaded or model_1 is None:
        raise HTTPException(status_code=500, detail="Modelo 1 no cargado")
    
    try:
        # Preprocesar los datos
        df_processed = preprocess_input(input_data, feature_names_1)
        
        # Realizar predicción
        prediction = model_1.predict(df_processed)[0]
        probabilities = model_1.predict_proba(df_processed)[0]
        
        # Convertir predicción a clase original
        predicted_class = label_encoder_1.inverse_transform([prediction])[0]
        
        # Calcular confianza (máxima probabilidad)
        confidence = float(np.max(probabilities) * 100)
        
        # Crear diccionario de probabilidades
        prob_dict = {}
        for i, prob in enumerate(probabilities):
            level = label_encoder_1.inverse_transform([i])[0]
            prob_dict[f"Nivel_{level}"] = round(float(prob * 100), 2)
        
        # Generar interpretación
        interpretation = NIVEL_HABITO_MAP.get(predicted_class, "Clasificación desconocida")
        interpretation += f" (Confianza: {confidence:.1f}%)"
        
        return PredictionOutputHabito(
            clasificacion=str(predicted_class),
            confianza=round(confidence, 2),
            probabilidades=prob_dict,
            interpretacion=interpretation,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la predicción: {str(e)}")

@app.post("/modelo2/predict", response_model=PredictionOutputPropension)
async def predict_propension(input_data: PredictionInput):
    if not models_loaded or model_2 is None:
        raise HTTPException(status_code=500, detail="Modelo 2 no cargado")
    
    try:
        # Preprocesar los datos
        df_processed = preprocess_input(input_data, feature_names_2)
        
        # Realizar predicción
        prediction = model_2.predict(df_processed)[0]
        probabilities = model_2.predict_proba(df_processed)[0]
        
        # Convertir predicción a clase original
        predicted_class = label_encoder_2.inverse_transform([prediction])[0]
        
        # Calcular confianza (máxima probabilidad)
        confidence = float(np.max(probabilities) * 100)
        
        # Crear diccionario de probabilidades
        prob_dict = {}
        for i, prob in enumerate(probabilities):
            level = label_encoder_2.inverse_transform([i])[0]
            prob_dict[f"Propension_{level}"] = round(float(prob * 100), 2)
        
        # Generar interpretación
        interpretation = PROPENSION_AHORRO_MAP.get(predicted_class, "Clasificación desconocida")
        interpretation += f" (Confianza: {confidence:.1f}%)"
        
        return PredictionOutputPropension(
            clasificacion=str(predicted_class),
            confianza=round(confidence, 2),
            probabilidades=prob_dict,
            interpretacion=interpretation,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la predicción: {str(e)}")

@app.get("/validate-input")
async def validate_input_options():
    """Retorna las opciones válidas para cada campo de entrada"""
    return {
        "genero_options": GENERO_OPTIONS,
        "educacion_options": EDUCACION_OPTIONS,
        "frecuencia_scale": {
            "description": "Escala de 0 a 4",
            "values": FRECUENCIA_MAP
        },
        "ranges": {
            "edad": "18-100",
            "ingreso_mensual": "500-50000",
            "numero_tarjetas": "0-10",
            "ahorro_mensual": ">=0",
            "endeudamiento_mensual": ">=0",
            "monto_ocio": ">=0"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("Iniciando API de Predicción de Hábitos Financieros...")
    print("Modelo 1: Nivel de Hábito Financiero")
    print("Modelo 2: Propensión al Ahorro")
    print("Documentación disponible en: http://localhost:8000/docs")
    uvicorn.run(app, host="localhost", port=8000)
