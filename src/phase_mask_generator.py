"""
Phase mask generator for controlling which actions are available in each phase.
"""
import json
from typing import Dict, List, Set


class PhaseMaskGenerator:
    """Generates masks for each phase to restrict available actions."""
    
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
    
    PHASE_13_ACTIONS = {"qwen2.5_coder:7b", "deepseek_r1:8b", "llama3.1:8b", "ninguno"}
    
    PHASE_SUFFIXES = {
        14: "clasificacion",
        15: "regresion",
        16: "clustering",
    }
    
    def __init__(self, action_mapping_path: str):
        """
        Initialize the phase mask generator.
        
        Args:
            action_mapping_path: Path to the action_mapping.json file
        """
        with open(action_mapping_path, 'r') as f:
            mapping = json.load(f)
        
        self.idx_to_action = {int(k): v for k, v in mapping['idx_to_action'].items()}
        self.action_to_idx = mapping['action_to_idx']
        
        # Build masks for each phase
        self.phase_masks = self._build_phase_masks()
    
    def _build_phase_masks(self) -> Dict[int, Set[int]]:
        """
        Build masks for each phase.
        
        Returns:
            Dictionary mapping phase number to set of neuron indices for that phase
        """
        masks = {}
        
        # Phases 1-12: Based on prefixes
        for phase, prefix in self.PHASE_PREFIXES.items():
            masks[phase] = self._get_actions_by_prefix(prefix)
        
        # Phase 13: Exact actions
        masks[13] = self._get_exact_actions(self.PHASE_13_ACTIONS)
        
        # Phases 14-16: Based on suffixes
        for phase, suffix in self.PHASE_SUFFIXES.items():
            masks[phase] = self._get_actions_by_prefix(suffix)
        
        return masks
    
    def _get_actions_by_prefix(self, prefix: str) -> Set[int]:
        """Get all neuron indices for actions starting with a prefix."""
        indices = set()
        for action, idx in self.action_to_idx.items():
            if action.startswith(prefix):
                indices.add(idx)
        return indices
    
    def _get_exact_actions(self, actions: Set[str]) -> Set[int]:
        """Get neuron indices for exact action names."""
        indices = set()
        for action in actions:
            if action in self.action_to_idx:
                indices.add(self.action_to_idx[action])
        return indices
    
    def get_phase_mask(self, phase: int) -> Set[int]:
        """
        Get the mask for a specific phase.
        
        Args:
            phase: Phase number (1-16)
        
        Returns:
            Set of neuron indices available in this phase
        """
        return self.phase_masks.get(phase, set())
    
    def apply_mask(self, probabilities: list, phase: int) -> list:
        """
        Apply phase mask to probabilities.
        
        Args:
            probabilities: List of output probabilities
            phase: Phase number
        
        Returns:
            Masked probabilities (same shape, non-phase neurons set to 0)
        """
        masked_probs = probabilities.copy()
        mask = self.get_phase_mask(phase)
        
        for i in range(len(masked_probs)):
            if i not in mask:
                masked_probs[i] = 0.0
        
        # Renormalize to maintain probability distribution
        total = sum(masked_probs)
        if total > 0:
            masked_probs = [p / total for p in masked_probs]
        
        return masked_probs
    
    def get_action_name(self, neuron_idx: int) -> str:
        """Get the action name for a neuron index."""
        return self.idx_to_action.get(neuron_idx, "unknown")
