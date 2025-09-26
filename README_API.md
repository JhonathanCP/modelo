# Instrucciones para ejecutar la API Dual de Predicción de Hábitos Financieros

## Archivos creados:

1. `best_model_complete.pkl` - Modelo 1: Nivel de Hábito Financiero
2. `best_model_propension_ahorro.pkl` - Modelo 2: Propensión al Ahorro
3. `api_model_predictor_dual.py` - API de FastAPI con ambos modelos
4. `requirements_api.txt` - Dependencias necesarias
5. `test_dual_api.py` - Script de pruebas para ambos modelos
6. `README_API.md` - Este archivo

## Pasos para ejecutar:

### 1. Instalar dependencias
```bash
pip install -r requirements_api.txt
```

### 2. Ejecutar la API Dual
```bash
python api_model_predictor_dual.py
```

La API estará disponible en: http://localhost:8001

### 3. Acceder a la documentación
- Documentación interactiva: http://localhost:8001/docs
- Documentación alternativa: http://localhost:8001/redoc

### 4. Endpoints disponibles:

#### Información General:
- `GET /` - Información básica de la API
- `GET /validate-input` - Opciones válidas para cada campo

#### Modelo 1 - Nivel de Hábito Financiero:
- `GET /modelo1/info` - Información detallada del modelo 1
- `POST /modelo1/predict` - Realizar predicción de hábitos financieros

#### Modelo 2 - Propensión al Ahorro:
- `GET /modelo2/info` - Información detallada del modelo 2
- `POST /modelo2/predict` - Realizar predicción de propensión al ahorro

### 5. Ejemplos de uso:

#### Predicción de Hábitos Financieros (Modelo 1):
```bash
curl -X POST "http://localhost:8001/modelo1/predict" \
     -H "Content-Type: application/json" \
     -d '{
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
     }'
```

#### Predicción de Propensión al Ahorro (Modelo 2):
```bash
curl -X POST "http://localhost:8001/modelo2/predict" \
     -H "Content-Type: application/json" \
     -d '{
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
     }'
```

#### Ejecutar pruebas automatizadas:
```bash
# Primero asegúrate de que la API esté ejecutándose
python api_model_predictor_dual.py

# En otra terminal, ejecuta las pruebas
pip install requests  # si no está instalado
python test_dual_api.py
```

## Formato de entrada (mismo para ambos modelos):

```json
{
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
```

## Formato de salida:

### Modelo 1 - Hábitos Financieros:
```json
{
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
```

### Modelo 2 - Propensión al Ahorro:
```json
{
  "clasificacion": "1",
  "confianza": 85.5,
  "probabilidades": {
    "Propension_0": 14.5,
    "Propension_1": 85.5
  },
  "interpretacion": "Alta propensión al ahorro - Excelente capacidad de ahorro (Confianza: 85.5%)",
  "timestamp": "2025-09-05T10:36:15.177817"
}
```

## Validaciones implementadas:

### Campos numéricos:
- `edad`: 18-100 años
- `ingreso_mensual`: 500-50,000
- `numero_tarjetas`: 0-10
- `ahorro_mensual`, `endeudamiento_mensual`, `monto_ocio`: >= 0

### Escalas de frecuencia (0-4):
- `presupuesta_gastos`: 0=Nunca, 1=Casi nunca, 2=Algunas veces, 3=Frecuente, 4=Muy frecuente
- `frecuencia_tarjeta`: 0=Nunca, 1=Casi nunca, 2=Algunas veces, 3=Frecuente, 4=Muy frecuente  
- `pago_minimo`: 0=Nunca, 1=Casi nunca, 2=Algunas veces, 3=Frecuente, 4=Muy frecuente

### Campos categóricos:
- `genero`: "M", "F", "Otro"
- `nivel_educacion`: "Primaria completa", "Secundaria completa", "Cursando técnica", "Técnica trunca", "Técnica completa", "Cursando universitaria", "Universitaria trunca", "Universitaria completa"

## Información del modelo:

- **Tipo**: XGBoost with SMOTE and RandomizedSearchCV
- **Accuracy**: 87.4%
- **Cross-validation accuracy**: 88.8%
- **Características**: 18 features
- **Clases**: 5 niveles de hábito financiero (1-5)

## Interpretación de niveles:

1. **Nivel 1**: Muy bajo nivel de hábito financiero - Se recomienda mejorar la planificación financiera
2. **Nivel 2**: Bajo nivel de hábito financiero - Es necesario desarrollar mejores hábitos
3. **Nivel 3**: Nivel medio de hábito financiero - Hay oportunidades de mejora
4. **Nivel 4**: Buen nivel de hábito financiero - Mantener y optimizar las prácticas actuales
5. **Nivel 5**: Excelente nivel de hábito financiero - Muy buena gestión financiera

## Solución de problemas:

1. **Error de modelo no cargado**: Asegúrate de que `best_model_complete.pkl` esté en el mismo directorio
2. **Error de dependencias**: Ejecuta `pip install -r requirements_api.txt`
3. **Puerto ocupado**: Cambia el puerto en `api_model_predictor.py` línea final
4. **Error de validación**: Verifica que todos los campos cumplan con las restricciones

## Estructura de archivos del proyecto:

```
MODELO/
├── 3_MODELAMIENTO_VARIABLE1.ipynb    # Notebook con el entrenamiento
├── best_model_complete.pkl           # Modelo exportado
├── api_model_predictor.py           # API de FastAPI
├── requirements_api.txt             # Dependencias
├── test_api.py                      # Script de pruebas
├── README_API.md                    # Instrucciones
└── dataset_final_con_objetivos.csv # Dataset original
```
