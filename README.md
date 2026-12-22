# 📦 Predicción de clientes insatisfechos en e-commerce (Olist)

**Proyecto Integrador ACA N.° 1 · Aprendizaje Automático & Redes Neuronales**
Especialización en Inteligencia Artificial · Corporación Unificada Nacional de Educación Superior (CUN)
Docente: Hamilton Rivera Flor · **Grupo 9:** Juan Nicolás Guevara Gracia · Diego Fernando Lozano Sandoval · Álvaro Andrés Ochoa Ponce

## Problema
La reseña negativa llega **después** de la entrega. Este proyecto estima, en el momento de la entrega, la probabilidad de que el cliente deje una reseña de 1–2 estrellas, para que el área de CRM contacte primero a los pedidos de mayor riesgo.

## Datos
*Brazilian E-Commerce Public Dataset by Olist* (Kaggle): 8 tablas integradas por pedido — órdenes, reseñas, ítems, productos, traducción de categorías, vendedores, pagos y clientes. 96 470 pedidos entregados, 13 % insatisfechos. El notebook descarga las tablas automáticamente.

## Modelos (validación temporal: prueba may–ago 2018)
| Modelo | ROC-AUC | PR-AUC | F1 | Captura top 10 % |
|---|---|---|---|---|
| Regresión logística | 0.719 | 0.291 | 0.345 | 34.5 % |
| **LightGBM** | **0.721** | **0.336** | **0.369** | **36.9 %** |
| Red neuronal MLP (128-64) | 0.704 | 0.305 | 0.332 | 34.1 % |

## Estructura
```
├── ACA1_Insatisfaccion_Olist_Grupo9.ipynb   # integración, EDA, limpieza, 3 modelos, evaluación, exportación
├── app.py                                   # aplicación Streamlit
├── requirements.txt
├── models/                                  # pipelines entrenados (joblib) + metadata.json
├── figs/                                    # gráficos usados en la app y el póster
└── data/pedidos_ejemplo.csv                 # 200 pedidos de prueba para la pestaña "Priorizar un lote"
```

## Ejecutar
```bash
pip install -r requirements.txt
streamlit run app.py
```
Para reentrenar: abrir el notebook y ejecutar todas las celdas (≈ 1 minuto en CPU).
