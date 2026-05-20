# Guion para video de presentación

## Predicción de acciones sin bola de cristal

**Equipo:** Error Cuadrático Capital  
**Duración sugerida:** 7 minutos  
**Estructura:** 5 minutos del análisis original + 2 minutos de opciones reales  
**Fecha de datos observada en la app:** 19 de mayo de 2026

> No prometemos rentabilidad: simulamos escenarios, medimos error, comunicamos riesgo y valoramos la flexibilidad de decidir bajo incertidumbre.

## 0:00 - 0:40 | Presentación del problema

Buenos días. Somos Error Cuadrático Capital, un equipo de consultoría financiera.

Don Rigoberto quiere invertir en cuatro acciones del mercado estadounidense, pero no quiere una recomendación basada en intuición. Por eso construimos una aplicación en Streamlit que compara modelos de simulación, mide su desempeño con datos históricos y proyecta escenarios para el próximo mes.

Las acciones analizadas son AAPL, AMZN, JPM y XOM, que representan sectores distintos: tecnología, consumo discrecional, financiero y energía. Esta diversificación permite comparar activos con diferentes fuentes de riesgo y tomar una decisión más informada.

## 0:40 - 1:30 | Explicación de los modelos

La aplicación compara tres modelos.

El primero es GBM, o Movimiento Browniano Geométrico. Este modelo simula precios usando una tendencia promedio y una volatilidad constante. Es simple y funciona como punto de referencia.

El segundo es Heston, que permite que la volatilidad cambie en el tiempo. Esto es importante porque en el mercado la incertidumbre no permanece fija: puede aumentar o disminuir según las condiciones financieras.

El tercero es Merton, que incorpora saltos en los precios. Este modelo intenta capturar movimientos bruscos causados por noticias, resultados financieros o eventos inesperados.

Para cada acción, la app estima parámetros con datos históricos y genera simulaciones Monte Carlo. Luego compara el desempeño de cada modelo con datos reales.

## 1:30 - 2:30 | Backtesting y RMSE

Después hacemos backtesting. Usamos una ventana histórica de dos años y separamos los últimos 21 días bursátiles como periodo de prueba.

Cada modelo simula precios para ese periodo y comparamos el precio promedio simulado contra el precio observado. La métrica usada es el RMSE, que mide el error de predicción. Entre menor sea el RMSE, mejor fue el ajuste del modelo.

Los modelos ganadores fueron:

| Acción | Modelo ganador | RMSE ganador |
|---|---:|---:|
| AAPL | Heston | 13.35 |
| AMZN | Merton | 15.37 |
| JPM | Merton | 13.90 |
| XOM | GBM | 5.48 |

Esto muestra que no hay un único modelo dominante para todas las acciones. Cada activo tiene una dinámica distinta: AAPL se ajustó mejor con volatilidad estocástica, AMZN y JPM con saltos, y XOM con un modelo más estable como GBM.

## 2:30 - 3:40 | Proyección a un mes

Con el modelo ganador de cada acción, proyectamos el precio para los próximos 21 días bursátiles.

Para AAPL, el precio actual observado es USD 298.97 y el precio esperado es USD 304.25, con un rango entre USD 273.36 y USD 341.01. Esto implica una valorización esperada de 1.77%.

Para AMZN, el precio actual es USD 259.34 y el precio esperado es USD 261.61, con un rango entre USD 226.20 y USD 301.03. Su valorización esperada es 0.87%, pero tiene la mayor amplitud de rango: 28.85%.

Para JPM, el precio actual es USD 295.70 y el precio esperado es USD 295.99, con un rango entre USD 258.88 y USD 330.42. La valorización esperada es baja, cercana a 0.10%.

Para XOM, el precio actual es USD 162.55 y el precio esperado es USD 164.45, con un rango entre USD 147.24 y USD 184.17. Su valorización esperada es 1.17%.

Estos rangos se construyen con percentiles: P5 como escenario inferior, P50 como precio esperado y P95 como escenario superior. La idea no es adivinar un precio exacto, sino entender el rango probable de resultados.

## 3:40 - 4:40 | Recomendación y asignación

Según los resultados, la acción con mejor expectativa de valorización es AAPL, con aproximadamente 1.77%.

La acción con menor incertidumbre relativa es AAPL, con una amplitud de rango de 22.63%, seguida muy de cerca por XOM, con 22.72%.

La acción con mayor riesgo relativo es AMZN, porque tiene la amplitud de rango más alta, cercana a 28.85%, y también el mayor RMSE relativo del grupo.

Al combinar precio esperado, riesgo y calidad predictiva del modelo, la acción más atractiva es AAPL. La cartera favorece AAPL y XOM porque tienen mejor balance entre valorización esperada, incertidumbre y ajuste del modelo. JPM conserva una participación intermedia, mientras que AMZN recibe menor peso por su mayor incertidumbre.

| Acción | Asignación sugerida |
|---|---:|
| AAPL | 38.62% |
| XOM | 36.82% |
| JPM | 16.52% |
| AMZN | 8.04% |

## 4:40 - 5:00 | Cierre ejecutivo del análisis base

La recomendación no promete rentabilidades. Lo que mostramos son escenarios simulados basados en datos históricos y modelos estadísticos.

Los precios reales pueden cambiar por noticias, tasas de interés, resultados financieros, liquidez o eventos que los modelos no capturan completamente.

En conclusión, para Don Rigoberto la opción más atractiva bajo este análisis es AAPL, acompañada de una diversificación relevante en XOM y JPM, manteniendo una exposición más baja en AMZN por su mayor incertidumbre.

## 5:00 - 7:00 | Estrategia de inversión con opciones reales

Además del análisis de acciones, agregamos una estrategia basada en opciones reales. Esto permite valorar no solo qué invertir hoy, sino también la flexibilidad de tomar mejores decisiones en el futuro.

La estrategia parte de una inversión inicial de USD 100.000, distribuida según la asignación sugerida por la app. Además, Don Rigoberto conserva la posibilidad de invertir USD 50.000 adicionales durante un horizonte de cuatro meses. Esa inversión adicional no se realiza automáticamente: se trata como una opción de expansión que debe evaluarse mes a mes.

Para esto construimos un árbol binomial mensual. El árbol usa la proyección de la cartera para estimar un factor alcista de 1.0738 y un factor bajista de 0.9313. En términos simples, cada mes la inversión puede moverse a un escenario favorable o desfavorable, y en cada nodo se decide si conviene mantener, expandir, modificar, reducir o abandonar.

El valor inicial de la opción de expansión es USD 3.026,01. Esto significa que la flexibilidad de no invertir los USD 50.000 de inmediato, sino esperar nueva información, tiene valor financiero. La estrategia total pasa de USD 100.000 a un valor estratégico de aproximadamente USD 103.026, considerando esa flexibilidad.

La decisión recomendada al inicio es mantener la inversión base y esperar. No conviene ejercer la expansión inmediatamente, porque el valor incremental todavía no compensa suficientemente el costo de comprometer los USD 50.000 adicionales.

En escenarios bajistas tempranos, la recomendación cambia. Si en el mes 1 el valor baja a USD 93.128,74, la app sugiere reducir posición. Si la caída se profundiza hacia USD 80.770,20 o USD 75.220,27, la recomendación es abandonar el proyecto, porque seguir invirtiendo destruiría valor y consumiría liquidez.

En escenarios intermedios, la decisión es modificar la estrategia. Esto ocurre cuando la cartera está cerca del punto de equilibrio: no hay suficiente evidencia para expandir, pero tampoco conviene abandonar. En ese caso, la gerencia debe rebalancear, esperar información y preservar flexibilidad.

La opción de expansión se ejerce únicamente en escenarios alcistas al final del horizonte. El umbral mínimo para expandir es que la inversión base alcance aproximadamente USD 115.300,86. En ese punto, el valor incremental de invertir los USD 50.000 adicionales supera el costo de expansión. En el mejor escenario, si la inversión base llega a USD 132.942,89, el valor de la opción aumenta a USD 16.471,45.

La conclusión financiera es que la flexibilidad gerencial crea valor porque evita comprometer capital en escenarios débiles y permite expandir solo cuando la información confirma una trayectoria favorable. Por eso, la estrategia recomendada no es invertir todo desde el inicio, sino invertir USD 100.000 hoy, monitorear mensualmente y reservar los USD 50.000 como opción de expansión.

El criterio final es claro: expandir si el valor de la cartera supera el umbral alcista, modificar o reducir si el desempeño es débil, y abandonar si el deterioro supera el límite de protección de capital.

## Frase de cierre sugerida

En inversión, la tranquilidad no viene de adivinar, sino de entender el riesgo y conservar la flexibilidad para decidir mejor.
