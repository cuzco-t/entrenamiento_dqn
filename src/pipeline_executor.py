"""
Main pipeline executor for the action selection process.
"""
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from src.neural_network import ModelLoader
from src.phase_mask_generator import PhaseMaskGenerator


class PipelineExecutor:
    """Executes the complete pipeline for selecting actions across phases."""
    
    # Phase information
    PHASE_NAMES = {
        1: "tratar_duplicados",
        2: "codificar_variables_binarias",
        3: "tratar_faltantes_numericos",
        4: "tratar_faltantes_strings",
        5: "codificar_variables_categoricas_rango_bajo",
        6: "codificar_variables_categoricas_rango_medio",
        7: "codificar_variables_categoricas_rango_alto",
        8: "tratar_outliers_numericos",
        9: "escalar_datos_numericos",
        10: "normalizar_datos_numericos",
        11: "crear_nueva_variable",
        12: "seleccionar_variables",
        13: "modelo_ml",
        14: "clasificacion",
        15: "regresion",
        16: "clustering",
    }
    
    # Phase prefixes for action matching
    PHASE_PREFIXES = {
        1: "tratar_duplicados",
        2: "codificar_variables_binarias",
        3: "tratar_faltantes_numericos",
        4: "tratar_faltantes_strings",
        5: "codificar_variables_categoricas_rango_bajo",
        6: "codificar_variables_categoricas_rango_medio",
        7: "codificar_variables_categoricas_rango_alto",
        8: "tratar_outliers_numericos",
        9: "escalar_datos_numericos",
        10: "normalizar_datos_numericos",
        11: "crear_nueva_variable",
        12: "seleccionar_variables",
    }
    
    def __init__(self,
                 model_path: str,
                 model_info_path: str,
                 action_mapping_path: str,
                 fases_acciones_path: str,
                 device: str = 'cpu'):
        """
        Initialize the pipeline executor.
        
        Args:
            model_path: Path to the .pt model
            model_info_path: Path to model_info.json
            action_mapping_path: Path to action_mapping.json
            fases_acciones_path: Path to fases_acciones.json
            device: Device to run on ('cuda' or 'cpu')
        """
        self.model_loader = ModelLoader(model_path, model_info_path, device)
        self.mask_generator = PhaseMaskGenerator(action_mapping_path)
        
        # Load fases_acciones for dimension mapping
        with open(fases_acciones_path, 'r') as f:
            self.fases_acciones = json.load(f)
        
        # Load action mapping
        with open(action_mapping_path, 'r') as f:
            action_map = json.load(f)
            self.idx_to_action = {int(k): v for k, v in action_map['idx_to_action'].items()}
        
        # Create phase action data lookup
        self.phase_actions_lookup = self._build_phase_actions_lookup()
    
    def _build_phase_actions_lookup(self) -> Dict[int, Dict]:
        """Build a lookup for phase actions by name/suffix."""
        lookup = {}
        
        for phase_data in self.fases_acciones:
            phase_num = phase_data['fase']
            lookup[phase_num] = {}
            
            for accion in phase_data['acciones']:
                action_name = accion['nombre']
                # Create a normalized key
                if action_name is None:
                    key = None
                else:
                    # Store by the original name
                    key = action_name
                    # Also store by alternative formats (with dashes instead of underscores)
                    alt_key = action_name.replace("_", "-")
                    lookup[phase_num][alt_key] = accion
                
                lookup[phase_num][key] = accion
        
        return lookup
    
    def run_pipeline(self,
                     task_type: str = 'clasificacion',
                     initial_input: np.ndarray = None) -> List[Dict]:
        """
        Run the complete pipeline.
        
        Args:
            task_type: Type of task ('clasificacion', 'regresion', or 'clustering')
            initial_input: Initial input vector (280 dimensions). If None, creates zeros vector.
        
        Returns:
            List of selected actions for each phase
        """
        # Initialize input vector
        if initial_input is None:
            input_vector = np.zeros(280)
        else:
            input_vector = initial_input.copy()
        
        # Determine number of phases to run (13 mandatory + 1 extra)
        num_phases = 14
        
        results = []
        
        for phase in range(1, num_phases + 1):
            # Get predictions from the model
            probabilities, argmax_neuron = self.model_loader.predict(input_vector)
            
            # Apply phase mask
            masked_probs = self.mask_generator.apply_mask(list(probabilities), phase)
            
            # Get the neuron with highest probability after masking
            selected_neuron = np.argmax(masked_probs)
            
            # Find the action number and dimension
            action_info = self._find_action_info(selected_neuron, phase)
            
            # Create result entry
            result_entry = {
                "fase": phase,
                "nombre": self.PHASE_NAMES.get(phase, f"fase_{phase}"),
                "accion": {
                    "numero": action_info['numero'],
                    "nombre": action_info['nombre'],
                    "dimension": action_info['dimension']
                }
            }
            
            results.append(result_entry)
            
            # Update input vector: set the corresponding dimension to 1
            dimension = action_info['dimension']
            if dimension is not None and dimension < len(input_vector):
                input_vector[dimension] = 1
        
        return results
    
    def _find_action_info(self, neuron_idx: int, phase: int) -> Dict:
        """
        Find action information for a selected neuron in a phase.
        
        Args:
            neuron_idx: The selected neuron index
            phase: The current phase
        
        Returns:
            Dictionary with action numero, nombre, and dimension
        """
        action_name = self.mask_generator.get_action_name(neuron_idx)
        
        # Find in fases_acciones
        if phase <= len(self.fases_acciones):
            phase_data = self.fases_acciones[phase - 1]
            
        # Get the full action name from the model's action mapping
        full_action_name = self.idx_to_action.get(neuron_idx, "unknown")
        
        # Extract suffix from full action name based on phase prefix
        suffix = self._extract_action_suffix(full_action_name, phase)
        
        # Look up in phase actions
        if phase <= len(self.fases_acciones):
            phase_lookup = self.phase_actions_lookup.get(phase, {})
            
            # Try to find the action by suffix
            if suffix in phase_lookup:
                accion = phase_lookup[suffix]
                return {
                    'numero': accion['numero'],
                    'nombre': accion['nombre'],
                    'dimension': accion['dimension']
                }
            
            # If suffix is None, look for None entry
            if suffix is None or suffix == "None":
                if None in phase_lookup:
                    accion = phase_lookup[None]
                    return {
                        'numero': accion['numero'],
                        'nombre': accion['nombre'],
                        'dimension': accion['dimension']
                    }
        
        # Fallback: return first action of the phase
        if phase <= len(self.fases_acciones):
            first_action = self.fases_acciones[phase - 1]['acciones'][0]
            return {
                'numero': first_action['numero'],
                'nombre': first_action['nombre'],
                'dimension': first_action['dimension']
            }
        
        return {'numero': -1, 'nombre': None, 'dimension': None}
    
    def _extract_action_suffix(self, full_action_name: str, phase: int) -> Optional[str]:
        """
        Extract the action suffix from the full action name.
        
        For example:
        - "tratar_duplicados_eliminar" -> "eliminar"
        - "codificar_variables_binarias_label_encoding" -> "label_encoding"
        """
        prefix = self.PHASE_PREFIXES.get(phase, "")
        
        if phase == 13:
            # Phase 13 uses exact matches
            return full_action_name
        
        if phase <= 12 and prefix:
            # Standard phase (1-12)
            if full_action_name.startswith(prefix + "_"):
                suffix = full_action_name[len(prefix) + 1:]
                # Handle "None" string
                if suffix == "None":
                    return None
                return suffix
        elif phase in [14, 15, 16]:
            # Extra phases (14-16) for task type
            if phase == 14 and full_action_name.startswith("clasificacion_"):
                return full_action_name[len("clasificacion_"):]
            elif phase == 15 and full_action_name.startswith("regresion_"):
                return full_action_name[len("regresion_"):]
            elif phase == 16 and full_action_name.startswith("clustering_"):
                return full_action_name[len("clustering_"):]
        
        return None