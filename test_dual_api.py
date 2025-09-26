import requests
import json

# Función para probar ambos modelos con el mismo ejemplo
def test_both_models():
    base_url = "http://localhost:8001"
    
    # Tu ejemplo específico
    data = {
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
    
    print("=== PRUEBA DE AMBOS MODELOS ===")
    print(f"Datos de entrada:")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    print()
    
    # Probar Modelo 1: Hábitos Financieros
    print("🔍 MODELO 1: NIVEL DE HÁBITO FINANCIERO")
    print("-" * 50)
    try:
        response = requests.post(f"{base_url}/modelo1/predict", json=data)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Predicción exitosa!")
            print(f"📊 Clasificación: Nivel {result['clasificacion']}")
            print(f"📈 Confianza: {result['confianza']}%")
            print(f"💡 Interpretación: {result['interpretacion']}")
            
            print(f"\n🎯 Probabilidades:")
            sorted_probs = sorted(result['probabilidades'].items(), 
                                key=lambda x: x[1], reverse=True)
            for nivel, prob in sorted_probs:
                print(f"   - {nivel}: {prob}%")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n")
    
    # Probar Modelo 2: Propensión al Ahorro
    print("💰 MODELO 2: PROPENSIÓN AL AHORRO")
    print("-" * 50)
    try:
        response = requests.post(f"{base_url}/modelo2/predict", json=data)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Predicción exitosa!")
            print(f"📊 Clasificación: {result['clasificacion']} ({'Alta' if result['clasificacion'] == '1' else 'Baja'} propensión)")
            print(f"📈 Confianza: {result['confianza']}%")
            print(f"💡 Interpretación: {result['interpretacion']}")
            
            print(f"\n🎯 Probabilidades:")
            sorted_probs = sorted(result['probabilidades'].items(), 
                                key=lambda x: x[1], reverse=True)
            for nivel, prob in sorted_probs:
                nivel_desc = "Baja propensión" if "0" in nivel else "Alta propensión"
                print(f"   - {nivel_desc}: {prob}%")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def test_api_info():
    base_url = "http://localhost:8001"
    
    print("\n=== INFORMACIÓN DE LOS MODELOS ===")
    
    # Información general
    try:
        response = requests.get(f"{base_url}/")
        if response.status_code == 200:
            info = response.json()
            print("✅ API funcionando")
            print(f"   Version: {info.get('version', 'N/A')}")
            print(f"   Modelos cargados: {info.get('models_loaded', False)}")
            print(f"   Endpoints disponibles:")
            for endpoint in info.get('endpoints', []):
                print(f"     - {endpoint}")
        else:
            print(f"❌ Error API: {response.status_code}")
    except Exception as e:
        print(f"❌ Error conectando a la API: {e}")
        return False
    
    # Información Modelo 1
    print(f"\n📊 MODELO 1:")
    try:
        response = requests.get(f"{base_url}/modelo1/info")
        if response.status_code == 200:
            info = response.json()
            print(f"   - Tipo: {info['modelo']}")
            print(f"   - Accuracy: {info['accuracy']:.4f}")
            print(f"   - CV Accuracy: {info['cross_validation_accuracy']:.4f}")
            print(f"   - Features: {len(info['features'])}")
            print(f"   - Clases: {info['classes']}")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    # Información Modelo 2
    print(f"\n💰 MODELO 2:")
    try:
        response = requests.get(f"{base_url}/modelo2/info")
        if response.status_code == 200:
            info = response.json()
            print(f"   - Tipo: {info['modelo']}")
            print(f"   - Accuracy: {info['accuracy']:.4f}")
            print(f"   - CV Accuracy: {info['cross_validation_accuracy']:.4f}")
            print(f"   - Features: {len(info['features'])}")
            print(f"   - Clases: {info['classes']}")
        else:
            print(f"   ❌ Error: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
    
    return True

def test_different_profiles():
    base_url = "http://localhost:8001"
    
    print("\n=== PRUEBA CON DIFERENTES PERFILES ===")
    
    # Perfil 1: Buenos hábitos, alto ahorro
    profile1 = {
        "edad": 35,
        "ingreso_mensual": 8000,
        "ahorro_mensual": 1600,  # 20% del ingreso
        "endeudamiento_mensual": 400,  # 5% del ingreso
        "monto_ocio": 400,  # 5% del ingreso
        "numero_tarjetas": 1,
        "presupuesta_gastos": 4,  # Siempre presupuesta
        "frecuencia_tarjeta": 1,  # Casi nunca usa tarjeta
        "pago_minimo": 0,  # Nunca paga mínimo
        "genero": "F",
        "nivel_educacion": "Universitaria completa"
    }
    
    # Perfil 2: Malos hábitos, bajo ahorro
    profile2 = {
        "edad": 22,
        "ingreso_mensual": 2000,
        "ahorro_mensual": 0,  # Sin ahorro
        "endeudamiento_mensual": 1000,  # 50% del ingreso
        "monto_ocio": 600,  # 30% del ingreso
        "numero_tarjetas": 5,
        "presupuesta_gastos": 0,  # Nunca presupuesta
        "frecuencia_tarjeta": 4,  # Muy frecuente uso de tarjeta
        "pago_minimo": 4,  # Siempre paga mínimo
        "genero": "M",
        "nivel_educacion": "Secundaria completa"
    }
    
    profiles = [
        ("Perfil Conservador (Buenos hábitos)", profile1),
        ("Perfil Riesgoso (Malos hábitos)", profile2)
    ]
    
    for profile_name, profile_data in profiles:
        print(f"\n🧑‍💼 {profile_name}")
        print("=" * 60)
        
        # Modelo 1
        try:
            response = requests.post(f"{base_url}/modelo1/predict", json=profile_data)
            if response.status_code == 200:
                result = response.json()
                print(f"📊 Hábitos Financieros: Nivel {result['clasificacion']} ({result['confianza']:.1f}%)")
            else:
                print(f"❌ Error Modelo 1: {response.status_code}")
        except Exception as e:
            print(f"❌ Error Modelo 1: {e}")
        
        # Modelo 2
        try:
            response = requests.post(f"{base_url}/modelo2/predict", json=profile_data)
            if response.status_code == 200:
                result = response.json()
                propension = "Alta" if result['clasificacion'] == '1' else "Baja"
                print(f"💰 Propensión al Ahorro: {propension} ({result['confianza']:.1f}%)")
            else:
                print(f"❌ Error Modelo 2: {response.status_code}")
        except Exception as e:
            print(f"❌ Error Modelo 2: {e}")

if __name__ == "__main__":
    print("🚀 PRUEBA COMPLETA DE LA API DUAL")
    print("Asegúrate de que la API esté ejecutándose en http://localhost:8001")
    print("Para ejecutar: python api_model_predictor_dual.py")
    print("=" * 70)
    
    # Probar información de la API
    if test_api_info():
        # Probar ambos modelos con el mismo ejemplo
        test_both_models()
        
        # Probar con diferentes perfiles
        test_different_profiles()
    
    print("\n" + "=" * 70)
    print("💡 Para ver la documentación interactiva:")
    print("   http://localhost:8001/docs")
    print("\n💡 Endpoints disponibles:")
    print("   - GET  /                     - Información general")
    print("   - GET  /modelo1/info         - Info Modelo 1 (Hábitos)")
    print("   - GET  /modelo2/info         - Info Modelo 2 (Propensión)")
    print("   - POST /modelo1/predict      - Predicción Hábitos")
    print("   - POST /modelo2/predict      - Predicción Propensión")
    print("   - GET  /validate-input       - Opciones de validación")
