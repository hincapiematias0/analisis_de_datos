# ==========================
# 1️⃣ Carga del dataset
# ==========================
# Importamos las librerías necesarias
import pandas as pd
import numpy as np  # sirve para cálculos matemáticos
from ucimlrepo import fetch_ucirepo
import seaborn as sns
import matplotlib.pyplot as plt

# Descargamos el dataset desde la librería ucimlrepo
heart_disease = fetch_ucirepo(id=45)

# Guardamos los datos en variables
X = heart_disease.data.features  # características (edad, sexo, etc)
y = heart_disease.data.targets   # diagnóstico (enfermedad o no)

# Unimos todo en un solo DataFrame
df = pd.concat([X, y], axis=1)

print("Vista general del dataset:")
print(df.head())

# ==========================
# 2️⃣ Limpieza de datos
# ==========================
print("\nValores nulos antes de la limpieza:")
print(df.isnull().sum())

# Eliminamos filas que tengan valores vacíos (NaN)
df = df.dropna()

print("\nValores nulos después de la limpieza:")
print(df.isnull().sum())

# 💬 Explicación (en lenguaje simple):
# Se eliminan los valores nulos porque representan datos faltantes.
# Por ejemplo, si falta el colesterol o el número de vasos, el análisis puede ser inexacto.
# Es mejor trabajar con datos completos para que las conclusiones sean más confiables.

# ==========================
# 3️⃣ Filtración de datos
# ==========================
# Filtramos pacientes mayores de 50 años
mayores_50 = df[df['age'] > 50]

# Filtramos mujeres (sex=0) con angina inducida por ejercicio (exang=1)
mujeres_angina = df[(df['sex'] == 0) & (df['exang'] == 1)]

print(f"\nPacientes mayores de 50 años: {len(mayores_50)}")
print(f"Mujeres con angina inducida por ejercicio: {len(mujeres_angina)}")

# 💬 Explicación:
# Estos filtros sirven para analizar subgrupos específicos de pacientes
# y ver si hay patrones o riesgos particulares en ellos.

# ==========================
# 4️⃣ Funciones agregadas
# ==========================
# Calculamos promedios con numpy
edad_promedio = np.mean(df['age'])
colesterol_promedio = np.mean(df['chol'])
presion_promedio = np.mean(df['trestbps'])

print(f"\nEdad promedio: {edad_promedio:.2f}")
print(f"Colesterol promedio: {colesterol_promedio:.2f} mg/dl")
print(f"Presión arterial promedio: {presion_promedio:.2f} mm Hg")

# 💬 Explicación:
# Aquí usamos np.mean() para sacar el promedio general.
# Esto nos da una idea del perfil típico de los pacientes del estudio.

# ==========================
# 5️⃣ Agrupaciones
# ==========================
# Agrupamos por sexo y enfermedad cardíaca
agrupado = df.groupby(['sex', 'num'])['age'].mean().reset_index()
print("\nEdad promedio por sexo y presencia de enfermedad:")
print(agrupado)

# 💬 Explicación:
# Agrupar ayuda a comparar. Aquí vemos si hombres o mujeres son más jóvenes o mayores
# cuando tienen o no enfermedad cardíaca.

# ==========================
# 6️⃣ Consolidación de datos
# ==========================
consolidado = df.groupby('sex').agg({
    'age': ['mean', 'max', 'min'],
    'chol': ['mean', 'max'],
    'trestbps': 'mean',
    'num': 'mean'   # antes estaba 'target', ahora corregido a 'num'
}).reset_index()

print("\nTabla consolidada:")
print(consolidado)

# 💬 Explicación:
# Esta tabla resume toda la información importante por sexo:
# promedios, máximos y mínimos de edad, colesterol y presión.
# Nos da una vista general para comparar hombres y mujeres.

# ==========================
# 7️⃣ Visualización de datos
# ==========================

# Distribución de la edad
plt.figure(figsize=(8,5))
sns.histplot(df['age'], kde=True, color='skyblue')
plt.title("Distribución de la Edad")
plt.xlabel("Edad")
plt.ylabel("Frecuencia")
plt.show()

# Relación entre colesterol y enfermedad cardíaca
plt.figure(figsize=(8,5))
sns.boxplot(x='num', y='chol', data=df)
plt.title("Relación entre Colesterol y Enfermedad Cardíaca")
plt.xlabel("Nivel de enfermedad (0 = sano, 1-4 = enfermo)")
plt.ylabel("Colesterol (mg/dl)")
plt.show()

# Comparación entre sexo y presencia de enfermedad
plt.figure(figsize=(6,5))
sns.countplot(x='sex', hue='num', data=df)
plt.title("Comparación entre Sexo y Enfermedad Cardíaca")
plt.xlabel("Sexo (0 = mujer, 1 = hombre)")
plt.ylabel("Cantidad de Pacientes")
plt.show()

# 💬 Explicación:
# Cada gráfico muestra algo diferente:
# - El primero enseña cuántos pacientes hay por edad.
# - El segundo muestra si el colesterol alto está ligado a la enfermedad.
# - El tercero compara hombres y mujeres con o sin enfermedad.

# ==========================
# 8️⃣ Conclusiones
# ==========================
print("""
Conclusiones:
-------------
1. La mayoría de los pacientes tienen entre 50 y 60 años,
   lo que demuestra que el riesgo crece con la edad.

2. Los niveles altos de colesterol están relacionados
   con más casos de enfermedad cardíaca.

3. Los hombres presentan más enfermedades cardíacas que las mujeres.

4. Es importante mantener hábitos saludables:
   comer bien, hacer ejercicio y controlar la presión arterial.
""")
