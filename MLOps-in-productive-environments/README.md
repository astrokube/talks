# MLOps-In-Productive-environments

## Descripción general

Esta charla tratará de abordar el ciclo completo de un proyecto de Machine Learning desde la fase experimental hasta su despliegue y mantenimiento en un entorno productivo. El objetivo es que el estudiante comprenda que el desarrollo de un modelo es solo una parte  de un sistema de ML en producción, y que adquiera una visión práctica de las herramientas, patrones arquitectónicos y decisiones de ingeniería que hacen posible su operación continua.

La exposición combina fundamentos teóricos con la demostración de un proyecto real desarrollado sobre la plataforma Databricks, utilizando un dataset de prueba (UCI Credit Card Default como caso de uso).

---


## Objetivos de aprendizaje

Al finalizar la sesión, el estudiante será capaz de:

1. Describir qué es Apache Spark, su modelo de computación distribuida y su posición en el ecosistema de procesamiento de datos a gran escala.
2. Explicar qué es Databricks, su relación con Spark y su integración con los principales proveedores cloud (AWS, Azure, GCP).
3. Identificar las diferencias fundamentales entre un entorno de investigación y un entorno de producción en proyectos de ML.
2. Describir los principales problemas que aborda MLOps: reproducibilidad, degradación de modelos y deuda técnica específica de ML.
3. Reconocer los niveles de madurez de un sistema MLOps y los componentes que caracterizan cada nivel.
4. Comprender la Medallion Architecture (Bronze / Silver / Gold) como patrón estándar de ingeniería de datos para ML.
5. Entender el rol del Feature Store y el problema del training-serving skew.
6. Describir el ciclo de vida de un modelo: experiment tracking, registro, evaluación y despliegue.
7. Aplicar el patrón Champion / Challenger como mecanismo de control de calidad antes del despliegue.
8. Diferenciar los modelos de serving online y batch, y los criterios para elegir entre ellos.
9. Comprender la importancia de la Infrastructure as Code (IaC) en entornos MLOps.
10. Identificar los roles profesionales en un equipo MLOps moderno.

---

## Contenidos

### Bloque 0 — Contexto tecnológico: Spark, Databricks y cloud (15 min)

0.1. Apache Spark
&nbsp;&nbsp;&nbsp;&nbsp;— Origen: proyecto de investigación de la UC Berkeley (2009), donado a la Apache Software Foundation
&nbsp;&nbsp;&nbsp;&nbsp;— Modelo de computación distribuida: driver, workers y el concepto de RDD
&nbsp;&nbsp;&nbsp;&nbsp;— Por qué Spark: procesamiento en memoria frente a MapReduce, APIs unificadas (batch, streaming, SQL, ML)
&nbsp;&nbsp;&nbsp;&nbsp;— El papel de Delta Lake: formato de almacenamiento transaccional sobre Parquet

0.2. Databricks
&nbsp;&nbsp;&nbsp;&nbsp;— Fundada en 2013 por los creadores de Spark
&nbsp;&nbsp;&nbsp;&nbsp;— Propuesta de valor: plataforma gestionada que abstrae la complejidad operativa de Spark
&nbsp;&nbsp;&nbsp;&nbsp;— Componentes principales: Workspace, Unity Catalog, Workflows, Lakeflow, Model Serving
&nbsp;&nbsp;&nbsp;&nbsp;— Posición en el mercado: Data + AI platform, alternativa y complemento a soluciones como Snowflake o BigQuery

0.3. Relación con cloud
&nbsp;&nbsp;&nbsp;&nbsp;— Databricks como servicio multi-cloud: AWS (S3), Azure (ADLS), GCP (GCS)
&nbsp;&nbsp;&nbsp;&nbsp;— Modelo de despliegue: el control plane lo gestiona Databricks, el data plane corre en la cuenta del cliente
&nbsp;&nbsp;&nbsp;&nbsp;— Serverless compute: abstracción del cluster, facturación por uso, sin gestión de infraestructura
&nbsp;&nbsp;&nbsp;&nbsp;— Unity Catalog como capa de governance unificada entre clouds

0.4. El ecosistema en una sola imagen
&nbsp;&nbsp;&nbsp;&nbsp;— De los datos en object storage (S3 / ADLS / GCS) al modelo en producción, todo dentro de la misma plataforma
&nbsp;&nbsp;&nbsp;&nbsp;— Por qué esto es relevante para MLOps: eliminación de integraciones frágiles entre herramientas dispares

---

### Bloque 1 — Del experimento a la producción (20 min)

1.1. El ciclo de vida real de un sistema de Machine Learning
&nbsp;&nbsp;&nbsp;&nbsp;— Research loop vs. Production loop
&nbsp;&nbsp;&nbsp;&nbsp;— Definición de entorno productivo y sus implicaciones

1.2. Los tres problemas fundamentales de ML en producción
&nbsp;&nbsp;&nbsp;&nbsp;— Reproducibilidad: dependencias, estado del entorno, orden de los datos
&nbsp;&nbsp;&nbsp;&nbsp;— Degradación silenciosa: data drift y concept drift
&nbsp;&nbsp;&nbsp;&nbsp;— Deuda técnica específica de ML (*Hidden Technical Debt in ML Systems*, Google, 2015)

1.3. Niveles de madurez MLOps
&nbsp;&nbsp;&nbsp;&nbsp;— Nivel 0: proceso manual
&nbsp;&nbsp;&nbsp;&nbsp;— Nivel 1: automatización del pipeline de entrenamiento
&nbsp;&nbsp;&nbsp;&nbsp;— Nivel 2: CI/CD completo para ML

---

### Bloque 2 — Ingeniería de datos para ML: Medallion Architecture (20 min)

2.1. El dato como activo crítico en sistemas MLOps
&nbsp;&nbsp;&nbsp;&nbsp;— Data versioning y linaje
&nbsp;&nbsp;&nbsp;&nbsp;— Contratos de calidad de datos

2.2. Medallion Architecture
&nbsp;&nbsp;&nbsp;&nbsp;— Capa Bronze: ingesta raw, append-only, audit trail
&nbsp;&nbsp;&nbsp;&nbsp;— Capa Silver: limpieza, validación automática y estandarización
&nbsp;&nbsp;&nbsp;&nbsp;— Capa Gold: features preparadas para el modelo, splits de entrenamiento y evaluación

2.3. Lakeflow Spark Declarative Pipelines (SDP)
&nbsp;&nbsp;&nbsp;&nbsp;— Streaming Tables vs. Materialized Views
&nbsp;&nbsp;&nbsp;&nbsp;— Definición de contratos de calidad mediante expectations
&nbsp;&nbsp;&nbsp;&nbsp;— Auto Loader para ingesta incremental

2.4. Feature Store
&nbsp;&nbsp;&nbsp;&nbsp;— Definición y justificación
&nbsp;&nbsp;&nbsp;&nbsp;— Training-serving skew: concepto y consecuencias
&nbsp;&nbsp;&nbsp;&nbsp;— Feature lookup en entrenamiento y serving

---

### Bloque 3 — Ciclo de vida del modelo (20 min)

3.1. Experiment Tracking con MLflow
&nbsp;&nbsp;&nbsp;&nbsp;— Registro de parámetros, métricas y artefactos
&nbsp;&nbsp;&nbsp;&nbsp;— Trazabilidad mediante tags: git SHA y job run ID
&nbsp;&nbsp;&nbsp;&nbsp;— Comparación y reproducibilidad de experimentos

3.2. Model Registry en Unity Catalog
&nbsp;&nbsp;&nbsp;&nbsp;— Versionado de modelos como artefactos de primera clase
&nbsp;&nbsp;&nbsp;&nbsp;— Aliases vs. stages: evolución del estándar en Unity Catalog
&nbsp;&nbsp;&nbsp;&nbsp;— Linaje entre datos, experimentos y versiones de modelo

3.3. Patrón Champion / Challenger
&nbsp;&nbsp;&nbsp;&nbsp;— Evaluación automática antes del despliegue
&nbsp;&nbsp;&nbsp;&nbsp;— Condition gate en pipelines de ML
&nbsp;&nbsp;&nbsp;&nbsp;— Comunicación entre tareas: task values

3.4. CI/CD para ML
&nbsp;&nbsp;&nbsp;&nbsp;— Diferencias con el CI/CD de software tradicional
&nbsp;&nbsp;&nbsp;&nbsp;— Los tres componentes que cambian de forma independiente: código, datos e hiperparámetros
&nbsp;&nbsp;&nbsp;&nbsp;— Estrategias de validación para cada componente

---

### Bloque 4 — Serving, monitorización e Infrastructure as Code (15 min)

4.1. Modelos de serving
&nbsp;&nbsp;&nbsp;&nbsp;— Online serving: endpoints REST, latencia, scale-to-zero
&nbsp;&nbsp;&nbsp;&nbsp;— Batch serving: jobs periódicos, predicciones pre-calculadas
&nbsp;&nbsp;&nbsp;&nbsp;— Criterios de elección según el caso de uso

4.2. Monitorización de modelos en producción
&nbsp;&nbsp;&nbsp;&nbsp;— Input drift: cambios en la distribución de features
&nbsp;&nbsp;&nbsp;&nbsp;— Output drift: cambios en la distribución de predicciones
&nbsp;&nbsp;&nbsp;&nbsp;— Ground truth: latencia del feedback real y estrategias de obtención

4.3. Infrastructure as Code con Databricks Asset Bundles
&nbsp;&nbsp;&nbsp;&nbsp;— Definición declarativa de pipelines, jobs y endpoints
&nbsp;&nbsp;&nbsp;&nbsp;— Gestión de entornos (dev / prod) mediante targets
&nbsp;&nbsp;&nbsp;&nbsp;— Despliegue reproducible desde control de versiones

---

### Bloque 5 — Cierre y perspectiva profesional (15 min)

5.1. Visión integrada del sistema completo
&nbsp;&nbsp;&nbsp;&nbsp;— Del dato crudo al endpoint en producción
&nbsp;&nbsp;&nbsp;&nbsp;— Trazabilidad end-to-end

5.2. Estado actual de la industria
&nbsp;&nbsp;&nbsp;&nbsp;— Distribución real de empresas por nivel de madurez MLOps
&nbsp;&nbsp;&nbsp;&nbsp;— Principales barreras organizativas y técnicas

5.3. Roles en un equipo MLOps moderno
&nbsp;&nbsp;&nbsp;&nbsp;— Data Scientist, Data Engineer y ML Engineer: responsabilidades y fronteras

5.4. Itinerario formativo recomendado

5.5. Preguntas y debate

---

## Tecnologías y herramientas utilizadas

| Herramienta | Uso en la sesión |
|---|---|
| Databricks | Plataforma principal: compute, pipelines, jobs y serving |
| Lakeflow SDP | Pipeline de datos con Medallion Architecture |
| MLflow | Experiment tracking y Model Registry |
| Databricks Feature Engineering | Feature Store y FeatureLookup |
| Databricks Asset Bundles | Infrastructure as Code |
| LightGBM + scikit-learn | Modelo de clasificación con preprocesado |
| Unity Catalog | Governance de datos y modelos |
| uv + hatchling | Gestión del entorno Python y packaging |

---

## Referencias

- Zaharia, M. et al. (2010). *Spark: Cluster Computing with Working Sets*. USENIX HotCloud.
- Armbrust, M. et al. (2020). *Delta Lake: High-Performance ACID Table Storage over Cloud Object Stores*. VLDB.
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS.
- Databricks. (2024). *Databricks Asset Bundles documentation*.
- MLflow. (2024). *MLflow Model Registry — Unity Catalog*.
- Zaharia, M. et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. VLDB.
- Google Cloud. (2021). *Practitioners Guide to MLOps*. Google Whitepaper.
