"""
Configuration file for the pipeline executor.
"""

# Paths
MODEL_PATH = "dqn_model_20260502_182413.pt"
MODEL_INFO_PATH = "model_info.json"
ACTION_MAPPING_PATH = "action_mapping.json"
FASES_ACCIONES_PATH = "fases_acciones.json"

# Device
DEVICE = "cuda"  # or "cpu"

# Input/Output
INPUT_SIZE = 280
OUTPUT_SIZE = 95

# Phase configuration
NUM_MANDATORY_PHASES = 13
NUM_EXTRA_PHASES = 1
TOTAL_PHASES = NUM_MANDATORY_PHASES + NUM_EXTRA_PHASES

# Phase prefixes for masking
PHASE_PREFIXES = {
    1: "tratar_duplicados",
    2: "codificar_variables_binarias",
    3: "tratar_faltantes_numericos",
    4: "tratar_faltantes_strings",
    5: "codificar_variables_categoricas_rango_bajo",
    6: "codificar_variables_categoricas_rango_medio",
    7: "codificar_variables_categoricas_rango_alto",
    8: "tratar_outliers",
    9: "escalar_datos_numericos",
    10: "normalizar_datos_numericos",
    11: "crear_nueva_variable",
    12: "seleccionar_variables",
}

# Phase 13 exact actions
PHASE_13_ACTIONS = {"qwen2.5_coder:7b", "deepseek_r1:8b", "llama3.1:8b", "ninguno"}

# Extra phases by task type
EXTRA_PHASES = {
    "clasificacion": 14,
    "regresion": 15,
    "clustering": 16,
}

# Logging
VERBOSE = True
