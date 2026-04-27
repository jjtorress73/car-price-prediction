# Proyecto de Sprint_7

Este proyecto tiene la finalidad de proporcionar más habilidades de la ingeniería de software, crear entornos virtuales
de Python así como el desarrollo de una aplicación Web y su control de versiones usando GitHub.

Se utilizara el archivo vehicles_us.csv y la creacion de un nuevo entorno virtual nombrado vehicles_env que tiene
las siguientes librerias:

- pandas
- numpy
- matplotlib
- seaborn
- ploty
- streamlit
- scipy
- archivo "requerimets.txt" para compatibilidad y reproducción del código
- EDA.ipynb
- app.py
- vehicles_us.xlsx
- 
## Instalación

``` 
pip install -r requeriments.txt

Uso
jupyter lab

## No se incluye el modelo por tamaño
Este se puede generar corriendo el archivo model_pipeline.py

# 🚗 Predicción de precio de autos usados

Aplicación desarrollada con **Python + Streamlit** para estimar el precio de vehículos usados mediante un modelo de regresión.

## 📊 Modelo
- Regresión lineal regularizada
- Variables:
  - model_year
  - odometer
  - cylinders
  - is_4wd
  - days_listed

## ⚙️ Cómo ejecutar

```bash
pip install -r requirements.txt
streamlit run app.py