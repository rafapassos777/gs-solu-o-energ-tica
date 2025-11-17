import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

#Carregamento e Preparação dos Dados

# Carregar o conjunto de dados
file_path = 'energy_efficiency_data.csv'
df = pd.read_csv(file_path)

# Definir as características (X) e os alvos (y)
features = [
    'Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area',
    'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution'
]
X = df[features]
y_heating = df['Heating_Load']
y_cooling = df['Cooling_Load']

#Treinamento e Avaliação do Modelo de AQUECIMENTO

print("### Treinando Modelo para Carga de Aquecimento ###")
# Dividir os dados
X_train, X_test, y_train_h, y_test_h = train_test_split(X, y_heating, test_size=0.2, random_state=42)

# Inicializar e treinar o modelo
model_heating = RandomForestRegressor(n_estimators=100, random_state=42)
model_heating.fit(X_train, y_train_h) # Modelo aprende os nomes aqui

# Avaliar o modelo
preds_h = model_heating.predict(X_test)
mae_h = mean_absolute_error(y_test_h, preds_h)
print(f"-> Modelo de Aquecimento treinado. MAE: {mae_h:.2f}")

#Treinamento e Avaliação do Modelo de RESFRIAMENTO

print("\n### Treinando Modelo para Carga de Resfriamento ###")
# Dividir os dados
X_train, X_test, y_train_c, y_test_c = train_test_split(X, y_cooling, test_size=0.2, random_state=42)

# Inicializar e treinar o modelo
model_cooling = RandomForestRegressor(n_estimators=100, random_state=42)
model_cooling.fit(X_train, y_train_c) # Modelo aprende os nomes aqui

# Avaliar o modelo
preds_c = model_cooling.predict(X_test)
mae_c = mean_absolute_error(y_test_c, preds_c)
print(f"-> Modelo de Resfriamento treinado. MAE: {mae_c:.2f}")

#Desenvolvimento da Solução: Simulador de Otimização

print("\n" + "="*50)
print("### SIMULADOR DE EFICIÊNCIA ENERGÉTICA ###")
print("="*50)

# Cenário 1: Edifício Base (Ineficiente)
base_building_df = X.iloc[[764]].copy()
base_actual_heating = y_heating.iloc[764]
base_actual_cooling = y_cooling.iloc[764]

print(f"\n--- EDIFÍCIO ATUAL (Base para Simulação) ---")
print(f"Características: Altura={base_building_df['Overall_Height'].values[0]}m, Compactação={base_building_df['Relative_Compactness'].values[0]}")
print(f"Consumo Real (do CSV): Aquecimento={base_actual_heating}, Resfriamento={base_actual_cooling}")

# Prever usando o DataFrame (sem warnings)
base_pred_heating = model_heating.predict(base_building_df)[0]
base_pred_cooling = model_cooling.predict(base_building_df)[0]
print(f"Consumo Previsto (Modelo): Aquecimento={base_pred_heating:.2f}, Resfriamento={base_pred_cooling:.2f}")


# Cenário 2: Edifício Proposto (Eficiente)
proposed_building_df = X.iloc[[0]].copy()

# Agora, modificamos o valor diretamente na coluna do DataFrame
proposed_building_df['Overall_Height'] = 3.5

print(f"\n--- EDIFÍCIO PROPOSTO (Otimizado) ---")
print(f"Características: Altura={proposed_building_df['Overall_Height'].values[0]}m, Compactação={proposed_building_df['Relative_Compactness'].values[0]}")

# Prever usando o DataFrame (sem warnings)
proposed_pred_heating = model_heating.predict(proposed_building_df)[0]
proposed_pred_cooling = model_cooling.predict(proposed_building_df)[0]
print(f"Consumo Previsto (Modelo): Aquecimento={proposed_pred_heating:.2f}, Resfriamento={proposed_pred_cooling:.2f}")


#Estimativa de Ganhos Ambientais e Econômicos

print("\n" + "="*50)
print("### ESTIMATIVA DE GANHOS (Resultado da Solução) ###")
print("="*50)

# Calcular a economia
heating_savings = base_pred_heating - proposed_pred_heating
cooling_savings = base_pred_cooling - proposed_pred_cooling
total_savings = heating_savings + cooling_savings

# Calcular a economia percentual
perc_heating_savings = (heating_savings / base_pred_heating) * 100
perc_cooling_savings = (cooling_savings / base_pred_cooling) * 100
perc_total_savings = (total_savings / (base_pred_heating + base_pred_cooling)) * 100

print(f"Redução na Carga de Aquecimento: {heating_savings:.2f} unidades (~{perc_heating_savings:.1f}%)")
print(f"Redução na Carga de Resfriamento: {cooling_savings:.2f} unidades (~{perc_cooling_savings:.1f}%)")
print("\n" + "-"*30)
print(f"REDUÇÃO TOTAL DE CONSUMO: {total_savings:.2f} unidades")
print(f"GANHO DE EFICIÊNCIA GERAL: {perc_total_savings:.1f}%")
print("="*50)
